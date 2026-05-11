from typing import List, Tuple, Set, Optional, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SBJS2GeminalEcho(BaseVQEAnsatz):
    """SBJ-S2-GeminalEcho: Spin-adapted distance Jastrow with pair-geminal mixer and echoed backflow.

    Deterministic, non-adaptive ansatz with:
      - Geminal mixer: synchronized iSWAP^θ on (pα,qα) and (pβ,qβ) for selected spatial pairs
      - OV mixer: iSWAP^φ on (iα,aα) and (iβ,aβ) for selected occupied-virtual pairs
      - Spin-scalar distance Jastrow: exp(-i γ_d (Z_{pα}+Z_{pβ})(Z_{qα}+Z_{qβ})) shared per distance d
      - Per-orbital spin-scalar phases: exp(-i ξ_p (Z_{pα}+Z_{pβ}))
      - Echoed second-order block composition for improved trainability

    Hyperparameters are fixed at construction; operator sets are built deterministically from simple
    geometric heuristics (index-distance in localized ordering) to keep the circuit fixed and
    independent of the device size other than natural scaling.

    Args:
        device (BaseDevice): Execution device
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (use only allowed getters)
        B (int, optional): Number of echoed blocks. Default 2
        k_gem (int, optional): Max geminal degree per spatial orbital. Default 2
        k_edge (int, optional): Max OV edges per occupied spatial orbital. Default 2
        distances (Optional[List[int]], optional): Explicit distance set D; if None, choose automatically. Default None
        include_phase_layer (bool, optional): Include per-orbital spin-scalar phase layer U_Z^{S2}. Default True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: Optional[int] = 2,
        k_gem: int = 2,
        k_edge: int = 2,
        distances: Optional[List[int]] = None,
        include_phase_layer: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use only allowed methods)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
            if not n_spin_orb:
                n_spin_orb = self.hamiltonian.get_spin_orbitals()
        except Exception:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if not n_spin_orb:
            n_spin_orb = self.n_qubits
        self.n_spin_orb: int = int(n_spin_orb)
        self.n_spatial_orb: int = max(0, self.n_spin_orb // 2)

        try:
            nelec = self.hamiltonian.get_active_electrons()
            if not nelec:
                nelec = self.hamiltonian.get_electrons()
        except Exception:
            nelec = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(max(0, min(self.n_qubits, nelec)))

        # Closed-shell HF partition
        self.n_occ_spatial: int = max(0, min(self.n_spatial_orb, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial_orb - self.n_occ_spatial)

        # Hyperparameters
        self.B: int = int(B if B is not None else 2)
        self.k_gem: int = int(max(0, k_gem))
        self.k_edge: int = int(max(0, k_edge))
        self.include_phase_layer: bool = bool(include_phase_layer)

        # Distance set D (automatic if not provided)
        if distances is None:
            if self.n_spatial_orb <= 1:
                self.D: List[int] = []
            elif self.n_spatial_orb == 2:
                self.D = [1]
            elif self.n_spatial_orb <= 6:
                self.D = [1, 2]
            else:
                self.D = [1, 2, 3]
        else:
            self.D = sorted(list({d for d in distances if 1 <= d < self.n_spatial_orb}))
        self.num_distances: int = len(self.D)

        # Build deterministic operator sets
        self.geminal_pairs: List[Tuple[int, int]] = self._build_geminal_pairs()
        self.ov_pairs: List[Tuple[int, int]] = self._build_ov_pairs()

        # Matchings for parallel scheduling (spatial-pair level, 4-wire sets)
        self.gem_matchings: List[List[int]] = self._edge_color_matchings(self.geminal_pairs)
        self.ov_matchings: List[List[int]] = self._edge_color_matchings(self.ov_pairs)

        # Parameter accounting per block
        self.num_gem_pairs: int = len(self.geminal_pairs)
        self.num_ov_pairs: int = len(self.ov_pairs)
        self.num_phase_params: int = self.n_spatial_orb if self.include_phase_layer else 0

        self.params_per_block: int = (
            self.num_distances  # Jastrow Γ
            + self.num_gem_pairs  # Geminal Θ
            + self.num_ov_pairs  # OV Φ
            + self.num_phase_params  # Per-orbital Ξ
        )
        self.n_params: int = self.B * self.params_per_block

    # -------------------------- helper builders --------------------------
    def _spin_wires(self, p: int) -> Tuple[int, int]:
        return 2 * p, 2 * p + 1

    def _edge_color_matchings(self, pairs: List[Tuple[int, int]]) -> List[List[int]]:
        """Greedy edge-coloring for spatial pairs; each pair uses four wires {pα,pβ,qα,qβ}."""
        matchings: List[List[int]] = []
        for idx, (p, q) in enumerate(pairs):
            p_a, p_b = self._spin_wires(p)
            q_a, q_b = self._spin_wires(q)
            wires_set = {p_a, p_b, q_a, q_b}
            placed = False
            for m in matchings:
                occupied: Set[int] = set()
                for j in m:
                    pp, qq = pairs[j]
                    pa, pb = self._spin_wires(pp)
                    qa, qb = self._spin_wires(qq)
                    occupied.update([pa, pb, qa, qb])
                if wires_set.isdisjoint(occupied):
                    m.append(idx)
                    placed = True
                    break
            if not placed:
                matchings.append([idx])
        return matchings

    def _build_geminal_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial_orb <= 1 or self.k_gem == 0:
            return pairs
        # Candidates sorted by distance, then index
        candidates: List[Tuple[int, int, int]] = []  # (dist, p, q)
        for p in range(self.n_spatial_orb):
            for q in range(p + 1, self.n_spatial_orb):
                candidates.append((abs(q - p), p, q))
        candidates.sort(key=lambda x: (x[0], x[1], x[2]))

        degree = [0] * self.n_spatial_orb
        for d, p, q in candidates:
            if degree[p] < self.k_gem and degree[q] < self.k_gem:
                pairs.append((p, q))
                degree[p] += 1
                degree[q] += 1
        return pairs

    def _build_ov_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_occ_spatial == 0 or self.n_virt_spatial == 0 or self.k_edge == 0:
            return pairs
        O = list(range(self.n_occ_spatial))
        V = list(range(self.n_occ_spatial, self.n_spatial_orb))
        for i in O:
            ranked = sorted(V, key=lambda a: abs(a - i))[: self.k_edge]
            for a in ranked:
                pairs.append((i, a))
        return pairs

    # -------------------------- gate primitives --------------------------
    def _iswap_rotation(self, theta: qml.numpy.ndarray, w1: int, w2: int) -> None:
        """Parametric iSWAP^θ = exp[-i (θ/2)(XX+YY)] via commuting XX and YY couplings."""
        qml.IsingXX(phi=theta, wires=[w1, w2])
        qml.IsingYY(phi=theta, wires=[w1, w2])

    # -------------------------- layers --------------------------
    def _apply_geminal_layer(self, thetas: qml.numpy.ndarray, scale: float) -> None:
        if self.num_gem_pairs == 0:
            return
        for matching in self.gem_matchings:
            for idx in matching:
                p, q = self.geminal_pairs[idx]
                pa, pb = self._spin_wires(p)
                qa, qb = self._spin_wires(q)
                angle = scale * thetas[idx]
                self._iswap_rotation(theta=angle, w1=pa, w2=qa)
                self._iswap_rotation(theta=angle, w1=pb, w2=qb)

    def _apply_ov_layer(self, phis: qml.numpy.ndarray, scale: float) -> None:
        if self.num_ov_pairs == 0:
            return
        for matching in self.ov_matchings:
            for idx in matching:
                i, a = self.ov_pairs[idx]
                ia, ib = self._spin_wires(i)
                aa, ab = self._spin_wires(a)
                angle = scale * phis[idx]
                self._iswap_rotation(theta=angle, w1=ia, w2=aa)
                self._iswap_rotation(theta=angle, w1=ib, w2=ab)

    def _apply_jastrow_layer(self, gammas: qml.numpy.ndarray, scale: float) -> None:
        if self.num_distances == 0 or self.n_spatial_orb <= 1:
            return
        for d_idx, d in enumerate(self.D):
            gamma_d = scale * gammas[d_idx]
            for p in range(self.n_spatial_orb - d):
                q = p + d
                pa, pb = self._spin_wires(p)
                qa, qb = self._spin_wires(q)
                # (Zpα+Zpβ)(Zqα+Zqβ) = sum of four ZZ terms, each as IsingZZ(phi=2*gamma)
                qml.IsingZZ(phi=2.0 * gamma_d, wires=[pa, qa])
                qml.IsingZZ(phi=2.0 * gamma_d, wires=[pa, qb])
                qml.IsingZZ(phi=2.0 * gamma_d, wires=[pb, qa])
                qml.IsingZZ(phi=2.0 * gamma_d, wires=[pb, qb])

    def _apply_phase_layer(self, xis: qml.numpy.ndarray) -> None:
        if not self.include_phase_layer or self.n_spatial_orb == 0:
            return
        for p in range(self.n_spatial_orb):
            pa, pb = self._spin_wires(p)
            xi = xis[p]
            qml.RZ(phi=2.0 * xi, wires=pa)
            qml.RZ(phi=2.0 * xi, wires=pb)

    def _apply_echo_block(self, block_params: qml.numpy.ndarray) -> None:
        idx = 0
        gammas = block_params[idx : idx + self.num_distances]
        idx += self.num_distances
        thetas = block_params[idx : idx + self.num_gem_pairs]
        idx += self.num_gem_pairs
        phis = block_params[idx : idx + self.num_ov_pairs]
        idx += self.num_ov_pairs
        xis = None
        if self.include_phase_layer:
            xis = block_params[idx : idx + self.num_phase_params]
            idx += self.num_phase_params

        # Echoed backflow block
        self._apply_geminal_layer(thetas=thetas, scale=0.5)
        self._apply_ov_layer(phis=phis, scale=0.5)
        self._apply_jastrow_layer(gammas=gammas, scale=0.5)

        self._apply_geminal_layer(thetas=thetas, scale=-1.0)
        self._apply_ov_layer(phis=phis, scale=-1.0)
        self._apply_jastrow_layer(gammas=gammas, scale=0.5)

        self._apply_geminal_layer(thetas=thetas, scale=0.5)
        self._apply_ov_layer(phis=phis, scale=0.5)

        if self.include_phase_layer and xis is not None:
            self._apply_phase_layer(xis=xis)

    # -------------------------- main circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SBJ-S2-GeminalEcho ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
                Per block layout: [Γ_d over d∈D | Θ over geminal pairs | Φ over OV pairs | (Ξ over spatial orbitals if enabled)]
        """
        # Prepare closed-shell HF reference |HF>
        hf = [1 if i < self.n_electrons else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        if self.params_per_block == 0 or self.B == 0:
            return

        offset = 0
        for _ in range(self.B):
            block = params[offset : offset + self.params_per_block]
            self._apply_echo_block(block_params=block)
            offset += self.params_per_block
