from typing import List, Tuple, Dict, Any, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress third-party deprecation warnings not controllable from this module
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class GOSPELAnsatz(BaseVQEAnsatz):
    """GOSPEL: One-Shot Gradient-Selected Pool Ansatz (number-preserving, XY/ZZ)

    One-shot selection of number-conserving two-local operators (XY and ZZ),
    edge-colored into K_c parallel groups, with per-qubit RZ phases.

    Defaults are designed for accuracy across a range of strongly/weakly correlated cases,
    while remaining O(N) per layer. Selection uses structure-based proxies for
    HF-gradient magnitudes to remain device- and problem-agnostic.

    Args:
        device: Execution device wrapper
        hamiltonian: Molecular Hamiltonian wrapper
        alpha_g: Selection budget factor; pick K = round(alpha_g * N_qubits) operators from the pool (excluding local ZZ stabilizers). Default 1.5
        delta_max: Max degree per qubit in the selected operator graph (overlap budget). Default 3
        K_c: Target number of color groups per operator family (XY and ZZ). Default 2
        include_local_stabilizers: Include local ZZ stabilizers Z_{pα}Z_{pβ}. Default True
        onsite_phases: Include per-qubit RZ in each layer. Default True
        L: Number of layers. If None, determined from an explained-score ratio heuristic in {2,3,4}
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        alpha_g: float = 1.5,
        delta_max: int = 3,
        K_c: int = 2,
        include_local_stabilizers: bool = True,
        onsite_phases: bool = True,
        L: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        try:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            n_spin_orb = self.n_qubits
        self.n_spin_orbitals: int = max(1, int(n_spin_orb))
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        # Hyperparameters
        # Avoid qml.numpy.clip to prevent numpy subclass warnings
        self.alpha_g: float = float(max(0.5, min(2.0, float(alpha_g))))
        self.delta_max: int = max(1, int(delta_max))
        self.K_c: int = max(1, int(K_c))
        self.include_local_stabilizers: bool = bool(include_local_stabilizers)
        self.onsite_phases: bool = bool(onsite_phases)

        # Build operator pools and one-shot selection
        self._build_one_shot_selection()

        # Determine L by explained-score ratio if not provided
        if L is None:
            rho = self._explained_ratio
            if rho > 0.8:
                self.L = 2
            elif rho > 0.6:
                self.L = 3
            else:
                self.L = 4
        else:
            self.L = max(1, int(L))

        # Parameter count per layer — must match actual circuit loops
        num_xy = sum(len(g) for g in self.xy_color_groups)
        num_zz = sum(len(g) for g in self.zz_color_groups)
        num_rz = self.n_qubits if self.onsite_phases else 0
        self.n_params: int = self.L * (num_xy + num_zz + num_rz)

    # ------------------------
    # Internal helpers
    # ------------------------
    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf_state(self) -> None:
        # Prepare Hartree-Fock occupation |111..1000..>
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, min(self.n_qubits, n_elec))
        # Use a plain Python list to avoid NumPy subclass deprecation warnings
        occ = [0] * self.n_qubits
        for i in range(n_elec):
            occ[i] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _spatial_ring_edges(self, M: int) -> List[Tuple[int, int]]:
        if M <= 1:
            return []
        edges = []
        for p in range(M):
            q = (p + 1) % M
            a, b = (p, q) if p < q else (q, p)
            if (a, b) not in edges:
                edges.append((a, b))
        return edges

    def _spatial_distance_edges(self, M: int, d: int) -> List[Tuple[int, int]]:
        if M <= 1 or d <= 0:
            return []
        edges = []
        seen = set()
        for p in range(M):
            q = (p + d) % M
            a, b = (p, q) if p < q else (q, p)
            if a == b:
                continue
            if (a, b) not in seen:
                seen.add((a, b))
                edges.append((a, b))
        return edges

    def _synthetic_score_xy(self, dist: int) -> float:
        # Larger score for closer spatial pairs
        return 1.0 / max(1, dist)

    def _synthetic_score_zz(self, dist: int) -> float:
        # Slightly smaller than XY by default
        return 0.8 / max(1, dist)

    def _edge_color_groups(self, pairs: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = list(pairs)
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
        # Keep K-1 groups, merge the rest
        base = groups[: max(1, K - 1)]
        tail: List[Tuple[int, int]] = []
        for g in groups[max(1, K - 1) :]:
            tail.extend(g)
        base.append(tail)
        return base

    def _build_one_shot_selection(self) -> None:
        M = self.n_spatial_orbitals
        # Candidate spatial edges by increasing distance
        candidates: List[Tuple[Tuple[int, int], int]] = []  # ((p,q), dist)
        # distance-1 ring
        for (p, q) in self._spatial_ring_edges(M):
            candidates.append(((p, q), 1))
        # add distance-2 if size permits
        if len(candidates) < 2 * M:
            for (p, q) in self._spatial_distance_edges(M, 2):
                candidates.append(((p, q), 2))
        # optional further distances, lightly
        if len(candidates) < 3 * M:
            for d in range(3, min(M, 5)):
                for (p, q) in self._spatial_distance_edges(M, d):
                    candidates.append(((p, q), d))

        # Build pool with synthetic gradient-like scores
        pool: List[Dict[str, Any]] = []
        total_score = 0.0

        # XY on same-spin channels for each spatial pair
        for (p, q), dist in candidates:
            s_xy = self._synthetic_score_xy(dist)
            total_score += 2 * s_xy
            pool.append({"type": "xy", "pair": (self._alpha_wire(p), self._alpha_wire(q)), "score": s_xy})
            pool.append({"type": "xy", "pair": (self._beta_wire(p), self._beta_wire(q)), "score": s_xy})

        # ZZ on same-spin channels for each spatial pair
        for (p, q), dist in candidates:
            s_zz = self._synthetic_score_zz(dist)
            total_score += 2 * s_zz
            pool.append({"type": "zz", "pair": (self._alpha_wire(p), self._alpha_wire(q)), "score": s_zz})
            pool.append({"type": "zz", "pair": (self._beta_wire(p), self._beta_wire(q)), "score": s_zz})

        # Local stabilizers Z_{pα}Z_{pβ}
        local_pairs: List[Tuple[int, int]] = []
        local_score = 0.0
        if self.include_local_stabilizers:
            for p in range(M):
                w1, w2 = self._alpha_wire(p), self._beta_wire(p)
                local_pairs.append((w1, w2))
                # High score to encourage inclusion
                local_score += 2.0
                pool.append({"type": "zz_local", "pair": (w1, w2), "score": 2.0})

        # Sort pool by descending absolute score
        pool.sort(key=lambda x: abs(x["score"]), reverse=True)

        # Selection budget (excluding local stabilizers which are included separately)
        K = int(round(self.alpha_g * float(self.n_qubits)))
        K = max(M, min(3 * M, K))  # safe bounds O(N)

        selected_xy: List[Tuple[int, int]] = []
        selected_zz: List[Tuple[int, int]] = []
        selected_set = set()
        deg: Dict[int, int] = {}

        explained = 0.0
        used = 0
        for item in pool:
            t = item["type"]
            pair = item["pair"]
            s = float(abs(item["score"]))

            if t == "zz_local":
                # Include local stabilizers regardless of K but respect degree softly
                w1, w2 = pair
                if (pair not in selected_set) and (deg.get(w1, 0) < self.delta_max + 1) and (deg.get(w2, 0) < self.delta_max + 1):
                    selected_zz.append(pair)
                    selected_set.add(pair)
                    deg[w1] = deg.get(w1, 0) + 1
                    deg[w2] = deg.get(w2, 0) + 1
                    explained += s
                continue

            if used >= K:
                continue

            w1, w2 = pair
            if (pair in selected_set) or (w1 == w2):
                continue
            if deg.get(w1, 0) >= self.delta_max or deg.get(w2, 0) >= self.delta_max:
                continue

            if t == "xy":
                selected_xy.append(pair)
            else:  # "zz"
                selected_zz.append(pair)
            selected_set.add(pair)
            deg[w1] = deg.get(w1, 0) + 1
            deg[w2] = deg.get(w2, 0) + 1
            explained += s
            used += 1

        denom = total_score + (local_score if self.include_local_stabilizers else 0.0)
        self._explained_ratio: float = float(explained / denom) if denom > 0 else 1.0

        # Edge-coloring into parallel groups and coalesce to K_c groups
        self.selected_xy_pairs: List[Tuple[int, int]] = selected_xy
        self.selected_zz_pairs: List[Tuple[int, int]] = selected_zz

        xy_groups = self._edge_color_groups(self.selected_xy_pairs)
        zz_groups = self._edge_color_groups(self.selected_zz_pairs)
        # Add local stabilizers into ZZ groups (as they are ZZ-type)
        if self.include_local_stabilizers and len(local_pairs) > 0:
            # Place locals into the earliest group where possible; otherwise create singleton groups
            for lp in local_pairs:
                placed = False
                for g in zz_groups:
                    if all((lp[0] not in e and lp[1] not in e) for e in g):
                        g.append(lp)
                        placed = True
                        break
                if not placed:
                    zz_groups.append([lp])
        # Coalesce to target K_c groups
        self.xy_color_groups: List[List[Tuple[int, int]]] = self._coalesce_groups(xy_groups, self.K_c)
        self.zz_color_groups: List[List[Tuple[int, int]]] = self._coalesce_groups(zz_groups, self.K_c)

    # ------------------------
    # Circuit
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the GOSPEL ansatz.

        Parameter ordering per layer l:
          - XY: iterate color groups in order, then pairs in each group (one angle per pair)
          - ZZ: iterate color groups in order, then pairs in each group (one angle per pair)
          - Onsite phases RZ per qubit (if enabled)
        """
        # Reference state
        self._prepare_hf_state()

        idx = 0
        for _ in range(self.L):
            # XY blocks
            for group in self.xy_color_groups:
                for (w1, w2) in group:
                    theta = params[idx]
                    idx += 1
                    # exp(-i theta/2 (XX+YY)) = IsingXX(theta) then IsingYY(theta)
                    qml.IsingXX(phi=theta, wires=[w1, w2])
                    qml.IsingYY(phi=theta, wires=[w1, w2])

            # ZZ blocks
            for group in self.zz_color_groups:
                for (w1, w2) in group:
                    alpha = params[idx]
                    idx += 1
                    # exp(-i alpha Z Z) = IsingZZ(phi=2*alpha)
                    qml.IsingZZ(phi=2.0 * alpha, wires=[w1, w2])

            # Onsite phases
            if self.onsite_phases:
                for w in range(self.n_qubits):
                    phi = params[idx]
                    idx += 1
                    qml.RZ(phi=phi, wires=w)

        # No measurements here; external VQE handles expectations
