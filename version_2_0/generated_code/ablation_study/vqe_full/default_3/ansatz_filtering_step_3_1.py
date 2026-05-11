from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SCPSAnsatz(BaseVQEAnsatz):
    """SCPS: Spin-Commuting Paired-Correlation HEA (correlated-pair XY+ZZ)

    Layer structure per the idea:
      - Spin-tied XY rotations on spatial-orbital pairs (p,q) applied to both spin channels (alpha, beta)
      - Correlated ZZ composite on the same (or pruned) spatial pairs
      - Onsite RZ phases on every spin orbital
      - Optional seniority-breaking cross-spin XY links (disabled by default)

    Pair selection and scheduling:
      - Spatial pairs are chosen by simple, device-agnostic topologies that do not require integrals
      - Edge-coloring groups are generated greedily for parallelizable matchings

    Args:
        device: execution device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        mode: 'MST' or 'TopKColor' for XY edge set. Default 'TopKColor'
        alpha_X: XY pair budget scaling ~ alpha_X * M (M = # spatial orbitals). Clipped to [0.5, 1.5]
        alpha_Z: ZZ pair budget scaling ~ alpha_Z * M. Clipped to [0.5, 1.5]
        K_X: target number of XY color groups (depth contribution)
        K_Z: target number of ZZ color groups (depth contribution)
        L: number of layers; if None, set by simple size-based heuristic in {2,3,4}
        onsite_phases: include per-qubit RZ phases in each layer
        enable_seniority_breaking: enable optional cross-spin XY links pα–qβ and pβ–qα (default False)
        K_sb: number of screened seniority-breaking pairs per layer when enabled; if None, set to min(2, max(1, M//4))
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mode: str = "TopKColor",
        alpha_X: float = 1.0,
        alpha_Z: float = 0.5,
        K_X: int = 2,
        K_Z: int = 1,
        L: int | None = None,
        onsite_phases: bool = True,
        enable_seniority_breaking: bool = False,
        K_sb: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.hamiltonian.get_active_spin_orbitals()
        # Map spin orbitals to spatial orbitals
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        # Hyperparameters (with safe defaults / clipping)
        self.mode: str = mode if mode in {"MST", "TopKColor"} else "TopKColor"
        self.alpha_X: float = float(qml.numpy.clip(alpha_X, 0.5, 1.5))
        self.alpha_Z: float = float(qml.numpy.clip(alpha_Z, 0.5, 1.5))
        self.K_X: int = max(1, int(K_X))
        self.K_Z: int = max(1, int(K_Z))
        self.onsite_phases: bool = bool(onsite_phases)
        self.enable_seniority_breaking: bool = bool(enable_seniority_breaking)

        # Default layered depth heuristic in {2,3,4}
        if L is None:
            M = self.n_spatial_orbitals
            L_calc = 2 + int(M >= 3) + int(M >= 6)
            self.L: int = max(2, min(4, L_calc))
        else:
            self.L = max(1, int(L))

        # Seniority-breaking budget
        if K_sb is None:
            M = self.n_spatial_orbitals
            self.K_sb: int = max(1, min(2, max(1, M // 4)))
        else:
            self.K_sb = max(1, int(K_sb))

        # Build spatial pair sets and color classes
        self.E_XY: List[Tuple[int, int]] = self._build_xy_pairs()
        self.XY_color_groups: List[List[Tuple[int, int]]] = self._edge_color_groups(self.E_XY)
        self.XY_color_groups = self._coalesce_groups(self.XY_color_groups, self.K_X)

        self.E_ZZ: List[Tuple[int, int]] = self._build_zz_pairs(self.E_XY)
        self.ZZ_color_groups: List[List[Tuple[int, int]]] = self._edge_color_groups(self.E_ZZ)
        self.ZZ_color_groups = self._coalesce_groups(self.ZZ_color_groups, self.K_Z)

        # Optional seniority-breaking cross-spin pairs (use subset of E_XY)
        if self.enable_seniority_breaking and len(self.E_XY) > 0:
            self.E_SB: List[Tuple[int, int]] = self.E_XY[: min(self.K_sb, len(self.E_XY))]
        else:
            self.E_SB = []

        # Parameter count per layer
        num_xy = len(self.E_XY)
        num_zz = len(self.E_ZZ)
        num_rz = self.n_qubits if self.onsite_phases else 0
        num_sb = len(self.E_SB)

        self.n_params: int = self.L * (num_xy + num_zz + num_sb + num_rz)

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _chain_edges(self, M: int) -> List[Tuple[int, int]]:
        if M <= 1:
            return []
        return [(p, p + 1) for p in range(M - 1)]

    def _ring_edges(self, M: int) -> List[Tuple[int, int]]:
        if M <= 1:
            return []
        edges = [(p, (p + 1) % M) for p in range(M)]
        # Remove wrap duplicate (M-1,0) if we want at most M edges unique with p<q
        unique = []
        seen = set()
        for u, v in edges:
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen:
                seen.add((a, b))
                unique.append((a, b))
        return unique

    def _distance_edges(self, M: int, d: int) -> List[Tuple[int, int]]:
        if M <= 1 or d <= 0:
            return []
        edges: List[Tuple[int, int]] = []
        seen = set()
        for p in range(M):
            q = (p + d) % M
            if p == q:
                continue
            a, b = (p, q) if p < q else (q, p)
            if (a, b) not in seen:
                seen.add((a, b))
                edges.append((a, b))
        return edges

    def _build_xy_pairs(self) -> List[Tuple[int, int]]:
        M = self.n_spatial_orbitals
        if M <= 1:
            return []

        target = int(round(self.alpha_X * M))
        target = max(1, min(max(1, 2 * M), target))  # safe bounds

        if self.mode == "MST":
            # Spanning chain (tree) up to target (<= M-1)
            base = self._chain_edges(M)
            return base[: min(len(base), max(1, min(target, M - 1)))]

        # TopKColor: start with ring nearest neighbors, then add distance-2 if budget remains
        candidates: List[Tuple[int, int]] = []
        candidates.extend(self._ring_edges(M))
        if len(candidates) < target:
            candidates.extend(self._distance_edges(M, 2))
        if len(candidates) < target:
            # fill with further distances if needed
            d = 3
            while len(candidates) < target and d <= max(3, M - 1):
                candidates.extend(self._distance_edges(M, d))
                d += 1
        # De-duplicate and cap to target
        seen = set()
        unique: List[Tuple[int, int]] = []
        for u, v in candidates:
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen:
                seen.add((a, b))
                unique.append((a, b))
            if len(unique) >= target:
                break
        return unique

    def _build_zz_pairs(self, E_XY: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        M = self.n_spatial_orbitals
        if M <= 1 or len(E_XY) == 0:
            return []
        target = int(round(self.alpha_Z * M))
        target = max(1, min(len(E_XY), target))
        return E_XY[:target]

    def _edge_color_groups(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        # Greedy maximal matching decomposition into parallelizable groups
        remaining = list(edges)
        groups: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            group: List[Tuple[int, int]] = []
            next_remaining: List[Tuple[int, int]] = []
            for (u, v) in remaining:
                if (u not in used) and (v not in used):
                    group.append((u, v))
                    used.add(u)
                    used.add(v)
                else:
                    next_remaining.append((u, v))
            groups.append(group)
            remaining = next_remaining
        return groups

    def _coalesce_groups(self, groups: List[List[Tuple[int, int]]], K: int) -> List[List[Tuple[int, int]]]:
        if len(groups) <= K:
            return groups
        base = groups[: max(1, K - 1)]
        tail: List[Tuple[int, int]] = []
        for g in groups[max(1, K - 1) :]:
            tail.extend(g)
        base.append(tail)
        return base

    def _prepare_hf_state(self) -> None:
        # Prepare Hartree-Fock occupation |111..1000..> on spin-orbital wires
        try:
            n_elec = self.hamiltonian.get_active_electrons()
        except Exception:
            n_elec = self.hamiltonian.get_electrons()
        n_elec = int(max(0, min(self.n_qubits, n_elec)))
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        if n_elec > 0:
            occ[:n_elec] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SCPS ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
                Layer-wise ordering per layer l:
                  - For each XY pair in E_XY (following XY_color_groups order): theta_{pq}^{(l)}
                  - For each ZZ pair in E_ZZ: zeta_{pq}^{(l)}
                  - For each seniority-breaking pair in E_SB (if enabled): eta_{pq}^{(l)}
                  - For each qubit i: gamma_i^{(l)} (if onsite_phases)
        """
        # Reference state
        self._prepare_hf_state()

        idx = 0
        M = self.n_spatial_orbitals

        for _ in range(self.L):
            # A) Spin-tied XY rotations on spatial pairs
            for group in self.XY_color_groups:
                for (p, q) in group:
                    if p < 0 or q < 0 or p >= M or q >= M:
                        continue
                    theta = params[idx]
                    idx += 1
                    # alpha channel
                    qml.IsingXY(phi=(-2.0 * theta), wires=[self._alpha(p), self._alpha(q)])
                    # beta channel
                    qml.IsingXY(phi=(-2.0 * theta), wires=[self._beta(p), self._beta(q)])

            # B) Correlated pair-locking ZZ composite
            for (p, q) in self.E_ZZ:
                if p < 0 or q < 0 or p >= M or q >= M:
                    continue
                zeta = params[idx]
                idx += 1
                # + Z_{pα}Z_{pβ}
                qml.IsingZZ(phi=zeta, wires=[self._alpha(p), self._beta(p)])
                # + Z_{qα}Z_{qβ}
                qml.IsingZZ(phi=zeta, wires=[self._alpha(q), self._beta(q)])
                # - Z_{pα}Z_{qβ}
                qml.IsingZZ(phi=-zeta, wires=[self._alpha(p), self._beta(q)])
                # - Z_{qα}Z_{pβ}
                qml.IsingZZ(phi=-zeta, wires=[self._alpha(q), self._beta(p)])

            # Optional: guarded seniority-breaking cross-spin XY links (angle tied across symmetric links)
            if self.enable_seniority_breaking and len(self.E_SB) > 0:
                for (p, q) in self.E_SB:
                    if p < 0 or q < 0 or p >= M or q >= M:
                        continue
                    eta = params[idx]
                    idx += 1
                    # pα–qβ and pβ–qα with the same angle
                    qml.IsingXY(phi=(-2.0 * eta), wires=[self._alpha(p), self._beta(q)])
                    qml.IsingXY(phi=(-2.0 * eta), wires=[self._beta(p), self._alpha(q)])

            # C) Onsite phases
            if self.onsite_phases:
                for w in range(self.n_qubits):
                    gamma = params[idx]
                    idx += 1
                    qml.RZ(phi=gamma, wires=w)

        # Note: No measurements here; handled by external VQE machinery
        # Parameters are consumed sequentially without reassignment, per requirements
