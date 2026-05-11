from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SASFUSEPHPlus(BaseVQEAnsatz):
    """SAS-FUSE-PH+ (mapping-aware, diagnostic v2.1) ansatz.

    Number- and S_z-preserving, distance-shared fused exchange with density phases,
    plus OV and OO/VV mixers. Independent of the number of qubits.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        B (int, optional): number of fused blocks. Defaults to 2.
        distances (Optional[List[int]], optional): list of spatial-orbital distances D to include.
            If None, use [1, 2, 4] clipped to valid range. Defaults to None.
        include_density_phases (bool, optional): include e^{-i gamma n_p n_q} phases. Defaults to True.
        include_pair_exchange (bool, optional): include compact 4-qubit SU(2) pair gadget terms. Defaults to False.
        pair_list (Optional[List[Tuple[int, int]]], optional): explicit list of spatial-orbital pairs (p,q)
            for the pair gadget. If None and include_pair_exchange is True, the first k_pairs nearest-neighbour
            pairs are used. Defaults to None.
        k_pairs (int, optional): number of default nearest-neighbour pairs if pair_list is None. Defaults to 2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        distances: Optional[List[int]] = None,
        include_density_phases: bool = True,
        include_pair_exchange: bool = False,
        pair_list: Optional[List[Tuple[int, int]]] = None,
        k_pairs: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # spatial orbitals and electrons (assume even-odd wires are alpha/beta of each spatial orbital)
        self.n_spatial = max(1, self.n_qubits // 2)
        self.n_electrons = int(self.hamiltonian.get_electrons())

        # default distances D = [1,2,4] clipped to [1, n_spatial-1]
        if distances is None:
            default_D = [1, 2, 4]
        else:
            default_D = list(distances)
        self.distances = [d for d in default_D if 1 <= d <= max(1, self.n_spatial - 1)]
        if len(self.distances) == 0 and self.n_spatial > 1:
            # ensure at least nearest neighbour if available
            self.distances = [1]

        self.include_density_phases = bool(include_density_phases)
        self.include_pair_exchange = bool(include_pair_exchange)

        # pair list for optional SU(2) gadget
        if self.include_pair_exchange:
            if pair_list is not None and len(pair_list) > 0:
                self.pair_list: List[Tuple[int, int]] = [
                    (int(p), int(q)) for (p, q) in pair_list if 0 <= p < q < self.n_spatial
                ]
            else:
                # default: first k_pairs nearest-neighbour pairs along the chain
                k = max(0, int(k_pairs))
                self.pair_list = [(p, p + 1) for p in range(min(k, max(0, self.n_spatial - 1)))]
        else:
            self.pair_list = []

        # blocks
        self.B = max(1, int(B))

        # parameter counting per block:
        # - phi1 (OV mixer), omega (OO/VV mixer), theta_d for each d, gamma_d for each d if enabled, pair angles for each pair, phi2 (OV mixer)
        # per block count = 2 (phi1, phi2) + 1 (omega) + len(D) [theta] + (len(D) if include_density_phases else 0) + |P| [vartheta]
        D_len = len(self.distances)
        P_len = len(self.pair_list)
        per_block = 2 + 1 + D_len + (D_len if self.include_density_phases else 0) + P_len
        self.n_params = self.B * per_block

    # ------------------------- helper utilities -------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _occupied_counts(self) -> Tuple[int, int]:
        # closed-shell by default; handle odd electrons gracefully
        n_alpha = min(self.n_spatial, (self.n_electrons + 1) // 2)
        n_beta = min(self.n_spatial, self.n_electrons // 2)
        return int(n_alpha), int(n_beta)

    def _prepare_hf(self) -> None:
        # Fill lowest spin orbitals up to Ne: first 2*n_beta (alpha,beta pairs) then possibly one extra alpha
        n_alpha, n_beta = self._occupied_counts()
        # fill paired orbitals
        for p in range(n_beta):
            qa, qb = self._alpha(p), self._beta(p)
            if qa < self.n_qubits:
                qml.PauliX(wires=qa)
            if qb < self.n_qubits:
                qml.PauliX(wires=qb)
        # if unpaired alpha
        if n_alpha > n_beta:
            p = n_beta
            qa = self._alpha(p)
            if qa < self.n_qubits:
                qml.PauliX(wires=qa)

    def _apply_exchange(self, w1: int, w2: int, theta: float) -> None:
        # e^{-i theta/2 (XX+YY)} = IsingXX(theta) * IsingYY(theta), since [XX,YY]=0 on 2q
        qml.IsingXX(phi=theta, wires=(w1, w2))
        qml.IsingYY(phi=theta, wires=(w1, w2))

    def _apply_density_phase(self, p: int, q: int, gamma: float) -> None:
        # Implements exp(-i gamma n_p n_q) with n_p = n_{pα}+n_{pβ}
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        # single-qubit Z rotations accumulate to RZ(-gamma) on each of the four wires
        for w in (pa, pb, qa, qb):
            qml.RZ(phi=-gamma, wires=w)
        # four ZZ entanglers with phi = gamma/2 (IsingZZ(phi) = exp(-i phi/2 Z⊗Z))
        for (u, v) in ((pa, qa), (pa, qb), (pb, qa), (pb, qb)):
            qml.IsingZZ(phi=gamma / 2.0, wires=(u, v))

    def _ov_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Pairs (alpha) and (beta) for OV mixer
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
        # Apply OV exchanges with shared angle phi across alpha and beta channels
        pairs_a, pairs_b = self._ov_pairs()
        for (u, v) in pairs_a:
            self._apply_exchange(u, v, phi)
        for (u, v) in pairs_b:
            self._apply_exchange(u, v, phi)

    def _nearest_neighbor_pairs(self, idxs: List[int]) -> List[Tuple[int, int]]:
        return [(idxs[i], idxs[i + 1]) for i in range(0, len(idxs) - 1)]

    def _apply_chain_exchange(self, orb_list: List[int], theta: float) -> None:
        # even and odd layers for parallelization within a chain of orbitals
        if len(orb_list) < 2:
            return
        # even layer
        for i in range(0, len(orb_list) - 1, 2):
            p, q = orb_list[i], orb_list[i + 1]
            self._apply_exchange(self._alpha(p), self._alpha(q), theta)
            self._apply_exchange(self._beta(p), self._beta(q), theta)
        # odd layer
        for i in range(1, len(orb_list) - 1, 2):
            p, q = orb_list[i], orb_list[i + 1]
            self._apply_exchange(self._alpha(p), self._alpha(q), theta)
            self._apply_exchange(self._beta(p), self._beta(q), theta)

    def _apply_oo_vv_mixer(self, omega: float) -> None:
        # within occupied and within virtual (alpha and beta separately)
        n_alpha, n_beta = self._occupied_counts()
        occ_a = list(range(n_alpha))
        vir_a = list(range(n_alpha, self.n_spatial))
        occ_b = list(range(n_beta))
        vir_b = list(range(n_beta, self.n_spatial))
        self._apply_chain_exchange(occ_a, omega)
        self._apply_chain_exchange(vir_a, omega)
        self._apply_chain_exchange(occ_b, omega)
        self._apply_chain_exchange(vir_b, omega)

    def _apply_distance_layer(self, d: int, theta: float, gamma: Optional[float], order: str) -> None:
        # order: 'XY_then_phase' or 'phase_then_XY'
        for p in range(0, self.n_spatial - d):
            q = p + d
            if order == "XY_then_phase":
                # exchange on alpha/beta
                self._apply_exchange(self._alpha(p), self._alpha(q), theta)
                self._apply_exchange(self._beta(p), self._beta(q), theta)
                if gamma is not None and self.include_density_phases:
                    self._apply_density_phase(p, q, gamma)
            else:
                if gamma is not None and self.include_density_phases:
                    self._apply_density_phase(p, q, gamma)
                self._apply_exchange(self._alpha(p), self._alpha(q), theta)
                self._apply_exchange(self._beta(p), self._beta(q), theta)

    def _apply_pair_su2_gadget(self, p: int, q: int, vartheta: float) -> None:
        # Compact 4-qubit gadget: correlated alpha/beta exchanges (approximate pair transfer)
        self._apply_exchange(self._alpha(p), self._alpha(q), vartheta)
        self._apply_exchange(self._beta(p), self._beta(q), vartheta)

    # ------------------------------ circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAS-FUSE-PH+ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat array of parameters with shape (n_params,).
                Order per block b:
                    [phi1, omega, {theta_d for d in distances}, {gamma_d for d in distances if enabled},
                     {vartheta_{pq} for (p,q) in pair_list}, phi2]
        """
        # Prepare HF state
        self._prepare_hf()

        # Partition distances into odd/even parity sets
        D_odd = [d for d in self.distances if d % 2 == 1]
        D_even = [d for d in self.distances if d % 2 == 0]

        D_len = len(self.distances)
        P_len = len(self.pair_list)

        idx = 0
        for _ in range(self.B):
            # extract block parameters in the specified order
            phi1 = params[idx]; idx += 1
            omega = params[idx]; idx += 1
            thetas = [params[idx + i] for i in range(D_len)]
            idx += D_len
            gammas: List[Optional[float]]
            if self.include_density_phases:
                gammas = [params[idx + i] for i in range(D_len)]
                idx += D_len
            else:
                gammas = [None] * D_len
            varts = [params[idx + i] for i in range(P_len)] if P_len > 0 else []
            idx += P_len
            phi2 = params[idx]; idx += 1

            # OV mixer (first)
            self._apply_ov_mixer(phi1)
            # OO/VV mixer
            self._apply_oo_vv_mixer(omega)

            # distance-shared fused layers
            # odd distances: XY then phase
            for d in D_odd:
                k = self.distances.index(d)
                self._apply_distance_layer(d=d, theta=thetas[k], gamma=gammas[k], order="XY_then_phase")
            # even distances: phase then XY
            for d in D_even:
                k = self.distances.index(d)
                self._apply_distance_layer(d=d, theta=thetas[k], gamma=gammas[k], order="phase_then_XY")

            # optional pair SU(2) gadget
            if P_len > 0:
                for (i_pair, (p, q)) in enumerate(self.pair_list):
                    self._apply_pair_su2_gadget(p, q, varts[i_pair])

            # OV mixer (second)
            self._apply_ov_mixer(phi2)
