from typing import List, Tuple, Dict, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class MinimalGaussianUntiedCASRefinedAnsatz(BaseVQEAnsatz):
    """Minimal On-Circuit Gaussian + Fully-Untied CAS L1 + Trainable-Stir Diagonals
    + Asymmetric Sandwich (L>=2) + Brickwork d=1–3 + Compact Pair-Hopping (Refined).

    Hardware-efficient, spin-adapted ansatz with O(N^2) parameters/gates, independent of qubit count.

    Hyperparameters default automatically from Hamiltonian sizes via get_* methods only.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian instance
        L (int, optional): total number of layers (>=2). Default auto: max(2, min(4, ceil(0.12*M_spatial))).
        d_max (int, optional): degree cap for CAS graph edges. Default 3.
        m_max (Optional[int], optional): max CAS spatial-orbital count; default auto: min(16, ceil(0.6*M_spatial)).
        tie_sharing (bool, optional): tie parameters by bins in sandwich layers. Default True.
        B_eps (Optional[int], optional): number of bins for Jastrow-stir edges. Default auto: min(3, max(1, ceil(m/6))).
        B_eta (Optional[int], optional): number of bins for pair-density stir. Default auto: min(3, max(1, ceil(m/6))).
        K_ref (Optional[int], optional): number of compact geminal reference seeds. Default auto: min(4, ceil(m/3)).
        K_pair (Optional[int], optional): number of compact pair-hopping terms. Default auto: min(4, ceil(m/3)).
        eps_cap (float, optional): absolute cap for stir angles. Default 0.05.

    Notes:
        - Only get_* methods of MolecularHamiltonian are used, per requirements.
        - Interleaved spin ordering is assumed: for spatial orbital s, wires (alpha=2s, beta=2s+1).
        - The optimized variables are provided via params in circuit(); their initialization is handled externally.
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
        K_ref: Optional[int] = None,
        K_pair: Optional[int] = None,
        eps_cap: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Dimensions from allowed methods only
        n_qubits = self.hamiltonian.get_n_qubits()
        spin_orb_all = self.hamiltonian.get_active_spin_orbitals()
        if spin_orb_all is None or spin_orb_all == 0:
            spin_orb_all = self.hamiltonian.get_spin_orbitals()
        if spin_orb_all is None or spin_orb_all == 0:
            spin_orb_all = n_qubits
        self.n_qubits = int(n_qubits)
        self.M_spatial = int(spin_orb_all // 2)

        # electrons from allowed methods
        nelec = self.hamiltonian.get_active_electrons()
        if nelec is None or nelec == 0:
            nelec = self.hamiltonian.get_electrons()
        self.n_electrons = int(min(max(0, nelec), self.n_qubits))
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

        # Choose CAS spatial orbital set (simple contiguous block from start, capped by m_max)
        self.m = int(min(self.m_max, self.M_spatial))
        self.cas_orbitals: List[int] = list(range(self.m))  # contiguous selection

        # Build degree-capped CAS edges using linear distance up to d_max
        self.edges_cas: List[Tuple[int, int]] = self._build_cas_edges(self.cas_orbitals, self.d_max)
        self.n_edges = len(self.edges_cas)

        # Bins
        auto_bins = min(3, max(1, math.ceil(self.m / 6)))
        if B_eps is None:
            B_eps = auto_bins
        if B_eta is None:
            B_eta = auto_bins
        self.B_eps = int(max(1, B_eps))
        self.B_eta = int(max(1, B_eta))

        # Sandwich bins
        self.B_sand = int(max(1, auto_bins))

        # Split edges into bins for different blocks
        self.edge_bins_eps: List[List[int]] = self._bin_indices(self.n_edges, self.B_eps)
        self.edge_bins_eta: List[List[int]] = self._bin_indices(self.n_edges, self.B_eta)
        self.edge_bins_sand: List[List[int]] = self._bin_indices(self.n_edges, self.B_sand)

        # Reference and pair-hopping pairs (occupied i, virtual a within CAS)
        occ_max = min(self.n_occ_spatial, self.m)
        virt_start = occ_max
        virt_max = self.m - virt_start
        occ_list = list(range(occ_max))
        virt_list = list(range(virt_start, self.m))
        ia_pairs: List[Tuple[int, int]] = []
        for i in occ_list:
            for a in virt_list[::-1]:
                if a > i:
                    ia_pairs.append((i, a))
        if K_ref is None:
            K_ref = min(4, math.ceil(self.m / 3))
        if K_pair is None:
            K_pair = min(4, math.ceil(self.m / 3))
        self.K_ref = int(min(max(0, K_ref), max(0, len(ia_pairs))))
        self.K_pair = int(min(max(0, K_pair), max(0, len(ia_pairs))))
        self.ref_pairs_ia: List[Tuple[int, int]] = ia_pairs[: self.K_ref]
        # Select pair-hopping pairs (different slice to diversify if possible)
        self.pairhop_pairs_ia: List[Tuple[int, int]] = ia_pairs[-self.K_pair :] if self.K_pair > 0 else []

        # Parameter layout (compute offsets)
        # Order: ref | chi(2) | theta_L1(n_edges) | lambda_L1(n_edges) | brickwork(3) |
        #        eps_bins(B_eps) | pair(K_pair) | PD_stir(2*B_eta) | sandwich((L-1)*3*B_sand)
        pos = 0
        self.off_ref = pos
        pos += self.K_ref

        self.off_chi = pos
        pos += 2  # chi1, chi2

        self.off_theta_L1 = pos
        pos += self.n_edges

        self.off_lambda_L1 = pos
        pos += self.n_edges

        self.off_brick = pos
        pos += 3  # v1, v2, v3

        self.off_eps = pos
        pos += self.B_eps

        self.off_pair = pos
        pos += self.K_pair

        self.off_pd = pos
        pos += 2 * self.B_eta

        self.off_sand = pos
        self.n_sand_params = (self.L - 1) * 3 * self.B_sand
        pos += self.n_sand_params

        self.n_params = pos

    # -------------------------- Helper methods --------------------------
    def _bin_indices(self, length: int, B: int) -> List[List[int]]:
        bins: List[List[int]] = [[] for _ in range(B)]
        if length <= 0:
            return bins
        for idx in range(length):
            bins[idx % B].append(idx)
        return bins

    def _build_cas_edges(self, cas: List[int], d_max: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        m = len(cas)
        for p_idx, p in enumerate(cas):
            for d in range(1, d_max + 1):
                q_idx = p_idx + d
                if q_idx < m:
                    q = cas[q_idx]
                    edges.append((p, q))
        return edges

    @staticmethod
    def _spin_wires(spatial: int) -> Tuple[int, int]:
        # Interleaved spin ordering: (alpha=2s, beta=2s+1)
        return 2 * spatial, 2 * spatial + 1

    def _apply_G_exchange(self, theta: float, p: int, q: int) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        if pa < self.n_qubits and qb < self.n_qubits:
            qml.OrbitalRotation(phi=theta, wires=[pa, qa, pb, qb])

    def _apply_J_jastrow(self, lam: float, p: int, q: int) -> None:
        # Spin-summed density-density via ZZ on all spin combinations
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        # Small-angle regime; use shared lam for each pair
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pa, qa])
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pa, qb])
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pb, qa])
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[pb, qb])

    def _apply_PD_pair_density(self, eta: float, p: int, q: int) -> None:
        # 4-body diagonal rotation representing P_p P_q ~ Z_pα Z_pβ Z_qα Z_qβ
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        qml.PauliRot(theta=eta, pauli_word="ZZZZ", wires=[pa, pb, qa, qb])

    def _apply_pair_hopping(self, kappa: float, i: int, a: int) -> None:
        ia, ib = self._spin_wires(i)
        aa, ab = self._spin_wires(a)
        qml.FermionicDoubleExcitation(weight=kappa, wires1=[ia, ib], wires2=[aa, ab])

    def _brick_pairs_distance(self, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(self.M_spatial):
            q = p + d
            if q < self.M_spatial:
                pairs.append((p, q))
        return pairs

    def _parity_pairs_d1(self, start: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(start, self.M_spatial - 1, 2):
            q = p + 1
            pairs.append((p, q))
        return pairs

    def _prepare_HF(self) -> None:
        # Prepare Hartree-Fock reference: fill first n_electrons spin orbitals
        bitstr = [0] * self.n_qubits
        for k in range(min(self.n_electrons, self.n_qubits)):
            bitstr[k] = 1
        qml.BasisState(state=qml.numpy.array(bitstr, dtype=int), wires=range(self.n_qubits))

    # -------------------------- Circuit definition --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit. See class docstring for structure.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # 0) HF reference
        self._prepare_HF()

        # Convenience
        edges = self.edges_cas
        n_edges = self.n_edges

        # 1) U_ref: compact geminal seeds
        for k in range(self.K_ref):
            xi = params[self.off_ref + k]
            i, a = self.ref_pairs_ia[k]
            self._apply_pair_hopping(kappa=xi, i=i, a=a)

        # 2) U_G^{min}: minimal on-circuit Gaussian (shared chi1, chi2)
        chi1 = params[self.off_chi + 0]
        chi2 = params[self.off_chi + 1]
        # distance-1 even-odd, then odd-even
        for start in (0, 1):
            for (p, q) in self._parity_pairs_d1(start=start):
                self._apply_G_exchange(theta=chi1, p=p, q=q)
        # distance-2
        for (p, q) in self._brick_pairs_distance(d=2):
            self._apply_G_exchange(theta=chi2, p=p, q=q)

        # 3) U_L1_full: fully untied CAS exchange + Jastrow
        for e in range(n_edges):
            p, q = edges[e]
            theta_e = params[self.off_theta_L1 + e]
            lam_e = params[self.off_lambda_L1 + e]
            self._apply_G_exchange(theta=theta_e, p=p, q=q)
            self._apply_J_jastrow(lam=lam_e, p=p, q=q)

        # 4) U_BW^{(1,2,3)}: Brickwork with shared params
        v1 = params[self.off_brick + 0]
        v2 = params[self.off_brick + 1]
        v3 = params[self.off_brick + 2]
        # d=1 even-odd and odd-even
        for start in (0, 1):
            for (p, q) in self._parity_pairs_d1(start=start):
                self._apply_G_exchange(theta=v1, p=p, q=q)
        # d=2
        for (p, q) in self._brick_pairs_distance(d=2):
            self._apply_G_exchange(theta=v2, p=p, q=q)
        # d=3
        for (p, q) in self._brick_pairs_distance(d=3):
            self._apply_G_exchange(theta=v3, p=p, q=q)

        # 5) U_J^{stir}: micro-conjugation around per-edge Jastrow (reuse L1 lambdas)
        for b, bin_edges in enumerate(self.edge_bins_eps):
            eps_b = params[self.off_eps + b]
            # cap stir angle magnitude
            if eps_b > self.eps_cap:
                eps_b = self.eps_cap
            if eps_b < -self.eps_cap:
                eps_b = -self.eps_cap
            for e in bin_edges:
                p, q = edges[e]
                lam_e = params[self.off_lambda_L1 + e]
                self._apply_G_exchange(theta=eps_b, p=p, q=q)
                self._apply_J_jastrow(lam=lam_e, p=p, q=q)
                self._apply_G_exchange(theta=-eps_b, p=p, q=q)

        # 6) U_pair: compact singlet pair-hopping
        for k in range(self.K_pair):
            kappa = params[self.off_pair + k]
            i, a = self.pairhop_pairs_ia[k]
            self._apply_pair_hopping(kappa=kappa, i=i, a=a)

        # 7) U_PD^{stir}: pair-density with stir, binned
        for b, bin_edges in enumerate(self.edge_bins_eta):
            eps_p = params[self.off_pd + 2 * b + 0]
            eta_b = params[self.off_pd + 2 * b + 1]
            # cap micro stir
            if eps_p > self.eps_cap:
                eps_p = self.eps_cap
            if eps_p < -self.eps_cap:
                eps_p = -self.eps_cap
            for e in bin_edges:
                p, q = edges[e]
                self._apply_G_exchange(theta=eps_p, p=p, q=q)
                self._apply_PD_pair_density(eta=eta_b, p=p, q=q)
                self._apply_G_exchange(theta=-eps_p, p=p, q=q)

        # 8) Sandwich layers for l=2..L with bin-tied params
        # per-layer params: for each bin s in 0..B_sand-1: [thetaA, lambda, thetaB]
        for ell in range(2, self.L + 1):
            base = self.off_sand + (ell - 2) * 3 * self.B_sand
            for s, bin_edges in enumerate(self.edge_bins_sand):
                thetaA = params[base + 3 * s + 0]
                lam = params[base + 3 * s + 1]
                thetaB = params[base + 3 * s + 2]
                for e in bin_edges:
                    p, q = edges[e]
                    self._apply_G_exchange(theta=thetaA, p=p, q=q)
                    self._apply_J_jastrow(lam=lam, p=p, q=q)
                    self._apply_G_exchange(theta=thetaB, p=p, q=q)

        # No measurements here; handled externally.
