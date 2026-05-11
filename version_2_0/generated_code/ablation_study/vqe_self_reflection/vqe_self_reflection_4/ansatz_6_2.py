from typing import List, Tuple, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TreeGaussianCASAltStirBrickworkPairHoppingV2Ansatz(BaseVQEAnsatz):
    """Tree-Gaussian Input + Fully-Untied CAS L1 + Alternating-Sign, Trainable-Stir Diagonals
    + Binned Asymmetric Sandwiches + Brickwork d=1–3 + Dual Mini-Layer Pair-Hopping (refined v2).

    O(N^2) parameter/gate scaling, qubit-count agnostic. Only MolecularHamiltonian get_* methods are used.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        L: total number of layers (>=2). Default auto: max(2, min(4, ceil(0.12*M_spatial))).
        d_max: CAS graph degree cap (default 3).
        m_max: maximum CAS spatial-orbital count. Default auto: min(16, ceil(0.6*M_spatial)).
        tie_sharing: if True, sandwich layers tie parameters per edge-bin; else untied per-edge.
        B_eps: number of bins for Jastrow stir (default auto: min(3, max(1, ceil(m/6)))).
        B_eta: number of bins for pair-density stir (default auto: min(3, max(1, ceil(m/6)))).
        B_sand: number of bins for sandwich layers when tie_sharing=True (default auto: min(3, max(1, ceil(m/6)))).
        K_ref: number of compact geminal reference seeds (default auto: min(4, ceil(m/3))).
        K_pair1: number of pair-hopping terms in first mini-layer (default auto: min(4, ceil(m/3))).
        K_pair2: number of pair-hopping terms in second mini-layer (default auto: min(4, ceil(m/3))).
        eps_cap: absolute cap for stir angles (default 0.05).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        d_max: int = 3,
        m_max: Optional[int] = None,
        tie_sharing: bool = True,
        B_eps: Optional[int] = None,
        B_eta: Optional[int] = None,
        B_sand: Optional[int] = None,
        K_ref: Optional[int] = None,
        K_pair1: Optional[int] = None,
        K_pair2: Optional[int] = None,
        eps_cap: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Dimensions using allowed methods only
        n_qubits = int(self.hamiltonian.get_n_qubits())
        spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if not spin_orb:
            spin_orb = self.hamiltonian.get_spin_orbitals()
        if not spin_orb:
            spin_orb = n_qubits
        self.n_qubits = n_qubits
        self.M_spatial = int(spin_orb // 2) if spin_orb else int(n_qubits // 2)

        nelec = self.hamiltonian.get_active_electrons()
        if not nelec:
            nelec = self.hamiltonian.get_electrons()
        self.n_electrons = int(min(max(0, nelec if nelec else 0), self.n_qubits))
        self.n_occ_spatial = int(self.n_electrons // 2)

        # Auto defaults
        if L is None:
            L = max(2, min(4, math.ceil(0.12 * max(1, self.M_spatial))))
        self.L = int(max(2, L))

        if m_max is None:
            m_max = min(16, math.ceil(0.6 * max(1, self.M_spatial)))
        self.m_max = int(max(1, m_max))

        self.d_max = int(max(1, d_max))
        self.tie_sharing = bool(tie_sharing)
        self.eps_cap = float(abs(eps_cap))

        # CAS selection: simple contiguous block of size m
        self.m = int(min(self.m_max, self.M_spatial))
        self.cas_orbitals: List[int] = list(range(self.m))

        # Degree-capped CAS edges (p,q) with 1 <= q-p <= d_max
        self.edges_cas: List[Tuple[int, int]] = self._build_cas_edges(self.cas_orbitals, self.d_max)
        self.n_edges = len(self.edges_cas)

        # Bins
        auto_bins = min(3, max(1, math.ceil(max(1, self.m) / 6)))
        if B_eps is None:
            B_eps = auto_bins
        if B_eta is None:
            B_eta = auto_bins
        if B_sand is None:
            B_sand = auto_bins
        self.B_eps = int(max(1, B_eps))
        self.B_eta = int(max(1, B_eta))
        self.B_sand = int(max(1, B_sand))

        # Pair lists (occupied i, virtual a within CAS)
        occ_max = min(self.n_occ_spatial, self.m)
        virt_start = occ_max
        occ_list = list(range(occ_max))
        virt_list = list(range(virt_start, self.m))
        ia_pairs: List[Tuple[int, int]] = []
        for i in occ_list:
            for a in virt_list:
                if a > i:
                    ia_pairs.append((i, a))

        if K_ref is None:
            K_ref = min(4, math.ceil(self.m / 3))
        if K_pair1 is None:
            K_pair1 = min(4, math.ceil(self.m / 3))
        if K_pair2 is None:
            K_pair2 = min(4, math.ceil(self.m / 3))
        self.K_ref = int(min(max(0, K_ref), len(ia_pairs)))
        self.K_pair1 = int(min(max(0, K_pair1), len(ia_pairs)))
        self.K_pair2 = int(min(max(0, K_pair2), len(ia_pairs)))

        # Choose IA pairs deterministically from opposite ends to diversify
        self.ref_pairs_ia: List[Tuple[int, int]] = ia_pairs[: self.K_ref]
        self.pairhop1_pairs_ia: List[Tuple[int, int]] = ia_pairs[: self.K_pair1]
        self.pairhop2_pairs_ia: List[Tuple[int, int]] = ia_pairs[-self.K_pair2 :] if self.K_pair2 > 0 else []

        # Edge bins for stirs
        self.edge_bins_eps: List[List[int]] = self._bin_indices(self.n_edges, self.B_eps)
        self.edge_bins_eta: List[List[int]] = self._bin_indices(self.n_edges, self.B_eta)

        # Sandwich binning versus untied
        if self.tie_sharing:
            self.sand_bins: List[List[int]] = self._bin_indices(self.n_edges, self.B_sand)
            self.sand_bins_count = self.B_sand
            self.sand_params_per_layer = 3 * self.B_sand
        else:
            # each edge is its own bin
            self.sand_bins = [[e] for e in range(self.n_edges)]
            self.sand_bins_count = self.n_edges
            self.sand_params_per_layer = 3 * self.n_edges

        # Parameter layout and counts
        pos = 0
        # U_ref
        self.off_ref = pos
        pos += self.K_ref
        # U_G^{tree}: chi_T, chi_T2
        self.off_tree = pos
        pos += 2
        # U_L1_full: theta_e and lambda_e per edge
        self.off_theta_L1 = pos
        pos += self.n_edges
        self.off_lambda_L1 = pos
        pos += self.n_edges
        # U_BW(d=1,2,3): v1, v2, v3
        self.off_brick = pos
        pos += 3
        # U_J^{alt-stir}: eps_b per bin (use L1 lambdas)
        self.off_epsJ = pos
        pos += self.B_eps
        # U_pair1
        self.off_pair1 = pos
        pos += self.K_pair1
        # U_pair2
        self.off_pair2 = pos
        pos += self.K_pair2
        # U_PD^{alt-stir}: per bin (eps'_b, eta_b)
        self.off_pd = pos
        pos += 2 * self.B_eta
        # Sandwich layers for ell=2..L: per layer, for each bin: thetaA, lambda, thetaB
        self.off_sand = pos
        self.n_sand_params = (self.L - 1) * self.sand_params_per_layer
        pos += self.n_sand_params

        self.n_params = pos

    # --------------------- Helpers ---------------------
    def _build_cas_edges(self, cas: List[int], dmax: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        m = len(cas)
        for i_idx, p in enumerate(cas):
            for d in range(1, dmax + 1):
                j_idx = i_idx + d
                if j_idx < m:
                    edges.append((p, cas[j_idx]))
        return edges

    @staticmethod
    def _bin_indices(length: int, B: int) -> List[List[int]]:
        bins: List[List[int]] = [[] for _ in range(B)]
        if length <= 0:
            return bins
        for idx in range(length):
            bins[idx % B].append(idx)
        return bins

    @staticmethod
    def _spin_wires(spatial: int) -> Tuple[int, int]:
        return 2 * spatial, 2 * spatial + 1

    def _apply_exchange(self, theta: float, p: int, q: int) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        qml.OrbitalRotation(phi=theta, wires=[pa, qa, pb, qb])

    def _apply_jastrow(self, lam: float, p: int, q: int) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pa, qa])
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pa, qb])
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pb, qa])
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pb, qb])

    def _apply_pair_density(self, eta: float, p: int, q: int) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        qml.PauliRot(theta=eta, pauli_word="ZZZZ", wires=[pa, pb, qa, qb])

    def _apply_pair_hop(self, kappa: float, i: int, a: int) -> None:
        ia, ib = self._spin_wires(i)
        aa, ab = self._spin_wires(a)
        qml.FermionicDoubleExcitation(weight=kappa, wires1=[ia, ib], wires2=[aa, ab])

    def _pairs_stride(self, stride: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(0, self.M_spatial - stride, 2 * stride):
            for k in range(stride):
                q = p + stride + k
                r = p + k
                if q < self.M_spatial:
                    pairs.append((r, q))
        return pairs

    def _brick_pairs_distance(self, d: int) -> List[Tuple[int, int]]:
        return [(p, p + d) for p in range(0, self.M_spatial - d)]

    def _parity_pairs_d1(self, start: int) -> List[Tuple[int, int]]:
        return [(p, p + 1) for p in range(start, self.M_spatial - 1, 2)]

    def _prepare_hf(self) -> None:
        bitstr = [0] * self.n_qubits
        for k in range(min(self.n_electrons, self.n_qubits)):
            bitstr[k] = 1
        qml.BasisState(state=qml.numpy.array(bitstr, dtype=int), wires=range(self.n_qubits))

    # --------------------- Circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # HF reference
        self._prepare_hf()

        edges = self.edges_cas
        n_edges = self.n_edges

        # U_ref: compact geminal seeds (double excitations on selected i->a pairs)
        for k in range(self.K_ref):
            xi = params[self.off_ref + k]
            i, a = self.ref_pairs_ia[k]
            self._apply_pair_hop(kappa=xi, i=i, a=a)

        # U_G^{tree}: two shared angles chi_T and chi_T2 in butterfly/tree pattern
        chi_T = params[self.off_tree + 0]
        chi_T2 = params[self.off_tree + 1]
        # First tree pass with chi_T
        stride = 1
        while stride < self.M_spatial:
            for (p, q) in self._pairs_stride(stride):
                self._apply_exchange(theta=chi_T, p=p, q=q)
            stride *= 2
        # Second tree pass with chi_T2
        stride = 1
        while stride < self.M_spatial:
            for (p, q) in self._pairs_stride(stride):
                self._apply_exchange(theta=chi_T2, p=p, q=q)
            stride *= 2

        # U_L1_full: fully untied exchange + Jastrow over CAS edges
        for e in range(n_edges):
            p, q = edges[e]
            theta_e = params[self.off_theta_L1 + e]
            lam_e = params[self.off_lambda_L1 + e]
            self._apply_exchange(theta=theta_e, p=p, q=q)
            self._apply_jastrow(lam=lam_e, p=p, q=q)

        # U_BW(d=1,2,3): shared brickwork exchanges
        v1 = params[self.off_brick + 0]
        v2 = params[self.off_brick + 1]
        v3 = params[self.off_brick + 2]
        for start in (0, 1):
            for (p, q) in self._parity_pairs_d1(start=start):
                self._apply_exchange(theta=v1, p=p, q=q)
        for (p, q) in self._brick_pairs_distance(d=2):
            self._apply_exchange(theta=v2, p=p, q=q)
        for (p, q) in self._brick_pairs_distance(d=3):
            self._apply_exchange(theta=v3, p=p, q=q)

        # U_J^{alt-stir}: alternating-sign stir around per-edge Jastrow (reuse L1 lambdas)
        for b, bin_edges in enumerate(self.edge_bins_eps):
            eps_b = params[self.off_epsJ + b]
            # clip
            if eps_b > self.eps_cap:
                eps_b = self.eps_cap
            if eps_b < -self.eps_cap:
                eps_b = -self.eps_cap
            sgn = 1.0 if (b % 2 == 0) else -1.0
            for e in bin_edges:
                p, q = edges[e]
                lam_e = params[self.off_lambda_L1 + e]
                self._apply_exchange(theta=sgn * eps_b, p=p, q=q)
                self._apply_jastrow(lam=lam_e, p=p, q=q)
                self._apply_exchange(theta=-sgn * eps_b, p=p, q=q)

        # U_pair1: first mini-layer pair-hopping
        for k in range(self.K_pair1):
            kappa = params[self.off_pair1 + k]
            i, a = self.pairhop1_pairs_ia[k]
            self._apply_pair_hop(kappa=kappa, i=i, a=a)

        # U_pair2: second mini-layer pair-hopping
        for k in range(self.K_pair2):
            kappa = params[self.off_pair2 + k]
            i, a = self.pairhop2_pairs_ia[k]
            self._apply_pair_hop(kappa=kappa, i=i, a=a)

        # U_PD^{alt-stir}: alternating-sign stir around pair-density
        for b, bin_edges in enumerate(self.edge_bins_eta):
            eps_p = params[self.off_pd + 2 * b + 0]
            eta_b = params[self.off_pd + 2 * b + 1]
            if eps_p > self.eps_cap:
                eps_p = self.eps_cap
            if eps_p < -self.eps_cap:
                eps_p = -self.eps_cap
            sgn = 1.0 if (b % 2 == 0) else -1.0
            for e in bin_edges:
                p, q = edges[e]
                self._apply_exchange(theta=sgn * eps_p, p=p, q=q)
                self._apply_pair_density(eta=eta_b, p=p, q=q)
                self._apply_exchange(theta=-sgn * eps_p, p=p, q=q)

        # Binned Asymmetric Sandwich layers for ell = 2..L
        for ell in range(2, self.L + 1):
            base = self.off_sand + (ell - 2) * self.sand_params_per_layer
            for s, bin_edges in enumerate(self.sand_bins):
                thetaA = params[base + 3 * s + 0]
                lam = params[base + 3 * s + 1]
                thetaB = params[base + 3 * s + 2]
                for e in bin_edges:
                    p, q = edges[e]
                    self._apply_exchange(theta=thetaA, p=p, q=q)
                    self._apply_jastrow(lam=lam, p=p, q=q)
                    self._apply_exchange(theta=thetaB, p=p, q=q)
        # No measurements here.
