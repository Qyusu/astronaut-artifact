from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SASALTFUSEPHPlusPlus(BaseVQEAnsatz):
    """SAS-ALT-FUSE-PH++ ansatz (Parity-aware, spin-relaxed, alternating-staggered fused layers).

    Independent of qubit count; preserves particle number and S_z; supports distance-shared
    XY exchanges with density (ZZ) phases, staggered spin-relaxation, OV mixers, and optional
    compact pair gadgets.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        B (int, optional): number of fused blocks. Defaults to 2.
        distances (Optional[List[int]], optional): distances D to include between spatial orbitals.
            If None, defaults to [1, 2, 4] clipped to valid range. Defaults to None.
        include_density_phases (bool, optional): include e^{-i gamma_d n_p n_q}. Defaults to True.
        enable_spin_relax (bool, optional): enable spin-relaxation deltas per distance. Defaults to True.
        stagger_alternation (bool, optional): use s_{pq}=(-1)^{p+q} staggering in exchanges. Defaults to True.
        enable_pair_exchange (bool, optional): include compact 4-qubit pair gadget per listed pair. Defaults to True.
        pair_list (Optional[List[Tuple[int, int]]], optional): explicit spatial-orbital pairs (p<q) for pair gadget.
            If None and enable_pair_exchange is True, uses nearest-neighbour pairs up to k_pairs. Defaults to None.
        k_pairs (int, optional): number of default nearest-neighbour pairs if pair_list is None. Defaults to 3.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        distances: Optional[List[int]] = None,
        include_density_phases: bool = True,
        enable_spin_relax: bool = True,
        stagger_alternation: bool = True,
        enable_pair_exchange: bool = True,
        pair_list: Optional[List[Tuple[int, int]]] = None,
        k_pairs: int = 3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Derived system sizes
        self.n_spatial = max(1, self.n_qubits // 2)
        self.n_electrons = int(self.hamiltonian.get_electrons())

        # Distances (default: [1,2,4] clipped into valid range)
        if distances is None:
            base_D = [1, 2, 4]
        else:
            base_D = list(distances)
        self.distances: List[int] = [
            d for d in base_D if 1 <= d <= max(1, self.n_spatial - 1)
        ]
        if len(self.distances) == 0 and self.n_spatial > 1:
            self.distances = [1]

        self.include_density_phases = bool(include_density_phases)
        self.enable_spin_relax = bool(enable_spin_relax)
        self.stagger_alternation = bool(stagger_alternation)
        self.enable_pair_exchange = bool(enable_pair_exchange)

        # Pair list for pair gadget
        if self.enable_pair_exchange:
            if pair_list is not None and len(pair_list) > 0:
                self.pair_list: List[Tuple[int, int]] = [
                    (int(p), int(q)) for (p, q) in pair_list if 0 <= p < q < self.n_spatial
                ]
            else:
                k = max(0, int(k_pairs))
                self.pair_list = [(p, p + 1) for p in range(min(k, max(0, self.n_spatial - 1)))]
        else:
            self.pair_list = []

        self.B = max(1, int(B))

        # Parameter counting per block
        D_len = len(self.distances)
        P_len = len(self.pair_list)
        per_block = 0
        # phi_ov1
        per_block += 1
        # theta_d for each d
        per_block += D_len
        # delta_d^{spin} for each d if enabled
        if self.enable_spin_relax:
            per_block += D_len
        # gamma_d for each d if enabled
        if self.include_density_phases:
            per_block += D_len
        # vartheta for each pair gadget if enabled
        per_block += P_len
        # phi_ov2
        per_block += 1

        self.n_params = self.B * per_block

    # ------------------------- helpers -------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _occupied_counts(self) -> Tuple[int, int]:
        # Closed-shell default with graceful handling of odd electron counts
        n_alpha = min(self.n_spatial, (self.n_electrons + 1) // 2)
        n_beta = min(self.n_spatial, self.n_electrons // 2)
        return int(n_alpha), int(n_beta)

    def _prepare_hf(self) -> None:
        # Hartree-Fock reference |HF> in spin-orbital ordering [pα, pβ] per spatial p
        n_alpha, n_beta = self._occupied_counts()
        # fill paired orbitals
        for p in range(n_beta):
            qa, qb = self._alpha(p), self._beta(p)
            if qa < self.n_qubits:
                qml.PauliX(wires=qa)
            if qb < self.n_qubits:
                qml.PauliX(wires=qb)
        # extra alpha if electrons are odd
        if n_alpha > n_beta:
            qa = self._alpha(n_beta)
            if qa < self.n_qubits:
                qml.PauliX(wires=qa)

    def _stagger_sign(self, p: int, q: int) -> int:
        if not self.stagger_alternation:
            return 1
        return 1 if ((p + q) % 2 == 0) else -1

    def _apply_xy(self, w1: int, w2: int, theta: float) -> None:
        # IsingXY(phi) implements exp(i phi/4 (XX+YY)); set phi = -2*theta for exp(-i theta/2 (XX+YY))
        qml.IsingXY(phi=-2.0 * theta, wires=(w1, w2))

    def _apply_density_phase(self, p: int, q: int, gamma: float) -> None:
        # Implements exp(-i gamma n_p n_q), with n_p = n_{pα}+n_{pβ}
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        # Local Z phase contributions
        for w in (pa, pb, qa, qb):
            qml.RZ(phi=-gamma, wires=w)
        # Pairwise ZZ entanglers
        for (u, v) in ((pa, qa), (pa, qb), (pb, qa), (pb, qb)):
            qml.IsingZZ(phi=gamma / 2.0, wires=(u, v))

    def _ov_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Construct OV pairs for alpha and beta channels
        n_alpha, n_beta = self._occupied_counts()
        occ_a = list(range(n_alpha))
        vir_a = list(range(n_alpha, self.n_spatial))
        occ_b = list(range(n_beta))
        vir_b = list(range(n_beta, self.n_spatial))
        pairs_a: List[Tuple[int, int]] = []
        pairs_b: List[Tuple[int, int]] = []
        if len(vir_a) > 0:
            for i, p in enumerate(occ_a):
                q = vir_a[i % len(vir_a)]
                pairs_a.append((self._alpha(p), self._alpha(q)))
        if len(vir_b) > 0:
            for i, p in enumerate(occ_b):
                q = vir_b[i % len(vir_b)]
                pairs_b.append((self._beta(p), self._beta(q)))
        return pairs_a, pairs_b

    def _apply_ov_mixer(self, phi: float) -> None:
        pairs_a, pairs_b = self._ov_pairs()
        for (u, v) in pairs_a:
            self._apply_xy(u, v, phi)
        for (u, v) in pairs_b:
            self._apply_xy(u, v, phi)

    def _apply_distance_stack(self, d: int, theta_eff: float, gamma: Optional[float], order: str) -> None:
        # Apply for all |p-q|=d across spatial orbitals
        for p in range(0, self.n_spatial - d):
            q = p + d
            if order == "XY_then_phase":
                self._apply_xy(self._alpha(p), self._alpha(q), theta_eff)
                self._apply_xy(self._beta(p), self._beta(q), theta_eff)
                if gamma is not None and self.include_density_phases:
                    self._apply_density_phase(p, q, gamma)
            else:
                if gamma is not None and self.include_density_phases:
                    self._apply_density_phase(p, q, gamma)
                self._apply_xy(self._alpha(p), self._alpha(q), theta_eff)
                self._apply_xy(self._beta(p), self._beta(q), theta_eff)

    def _apply_pair_gadget(self, p: int, q: int, vartheta: float) -> None:
        # Compact SU(2)-preserving 4-qubit gadget (alpha and beta correlated exchanges)
        self._apply_xy(self._alpha(p), self._alpha(q), vartheta)
        self._apply_xy(self._beta(p), self._beta(q), vartheta)

    # ------------------------------ circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAS-ALT-FUSE-PH++ ansatz circuit.

        Parameter order per block b:
            [phi_ov1,
             {theta_d for d in distances (in list order)},
             {delta_d^{spin} for d in distances (if enable_spin_relax)},
             {gamma_d for d in distances (if include_density_phases)},
             {vartheta_{pq} for (p,q) in pair_list (if enable_pair_exchange)},
             phi_ov2]
        """
        # HF state preparation
        self._prepare_hf()

        D = self.distances
        D_len = len(D)
        P_len = len(self.pair_list)

        # Partition distances into alternating sets: odd first stack, even second stack
        D_odd = [d for d in D if d % 2 == 1]
        D_even = [d for d in D if d % 2 == 0]

        idx = 0
        for _ in range(self.B):
            # 1) OV mixer (pre)
            phi_ov1 = params[idx]; idx += 1

            # 2) theta_d
            thetas = [params[idx + i] for i in range(D_len)]
            idx += D_len

            # 3) spin-relax deltas
            if self.enable_spin_relax:
                deltas = [params[idx + i] for i in range(D_len)]
                idx += D_len
            else:
                deltas = [0.0] * D_len

            # 4) density phases
            if self.include_density_phases:
                gammas = [params[idx + i] for i in range(D_len)]
                idx += D_len
            else:
                gammas = [None] * D_len

            # 5) pair gadget angles
            varts = []
            if self.enable_pair_exchange and P_len > 0:
                varts = [params[idx + i] for i in range(P_len)]
                idx += P_len

            # 6) OV mixer (post)
            phi_ov2 = params[idx]; idx += 1

            # pre OV
            self._apply_ov_mixer(phi_ov1)

            # Distance-shared fused stacks with alternating order
            # Stack 1: odd distances, XY then phase
            for d in D_odd:
                k = D.index(d)
                # use staggering sign s_{pq} via effective theta per pair inside stack
                # implement by splitting per pair to include s_{pq}*delta_d^{spin}
                for p in range(0, self.n_spatial - d):
                    q = p + d
                    s_pq = self._stagger_sign(p, q)
                    theta_eff = thetas[k] + s_pq * deltas[k]
                    # XY then phase
                    self._apply_xy(self._alpha(p), self._alpha(q), theta_eff)
                    self._apply_xy(self._beta(p), self._beta(q), theta_eff)
                    if gammas[k] is not None and self.include_density_phases:
                        self._apply_density_phase(p, q, gammas[k])

            # Stack 2: even distances, phase then XY
            for d in D_even:
                k = D.index(d)
                for p in range(0, self.n_spatial - d):
                    q = p + d
                    s_pq = self._stagger_sign(p, q)
                    theta_eff = thetas[k] + s_pq * deltas[k]
                    if gammas[k] is not None and self.include_density_phases:
                        self._apply_density_phase(p, q, gammas[k])
                    self._apply_xy(self._alpha(p), self._alpha(q), theta_eff)
                    self._apply_xy(self._beta(p), self._beta(q), theta_eff)

            # Optional pair gadgets
            if self.enable_pair_exchange and P_len > 0:
                for i_pair, (p, q) in enumerate(self.pair_list):
                    self._apply_pair_gadget(p, q, varts[i_pair])

            # post OV
            self._apply_ov_mixer(phi_ov2)
