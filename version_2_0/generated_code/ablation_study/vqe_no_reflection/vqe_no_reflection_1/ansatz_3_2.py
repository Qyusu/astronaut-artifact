from typing import Optional, List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ERGDP2CHLRS2JAnsatz(BaseVQEAnsatz):
    """ERGD-P2CH-LR-S2J: Low-Rank Ring Geminals + Skip-2, Binned Pair-Doubles, Split Jastrow.

    Number-conserving, S_z-conserving ansatz with O(M) parameters for M spatial orbitals.

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian interface (restricted API)
        L (int, optional): number of echoed blocks. Default 2.
        jastrow_distances (Optional[List[int]], optional): distance bins for Jastrow. Default None -> [1,2] (adds 3 if M>=6).
        pair_distances (Optional[List[int]], optional): distance bins for pair-doubles. Default None -> [1] (adds 2 if M>=6).
        enable_skip2 (Optional[bool], optional): enable skip-2 geminals. Default None -> auto (True if M>=6, else False).
        use_ranked_geminals (bool, optional): include small set of extra geminal edges. Default True.
        ranked_fraction (float, optional): fraction of M used for extra geminals (rounded). Default 0.05.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        jastrow_distances: Optional[List[int]] = None,
        pair_distances: Optional[List[int]] = None,
        enable_skip2: Optional[bool] = None,
        use_ranked_geminals: bool = True,
        ranked_fraction: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        so_active = self.hamiltonian.get_active_spin_orbitals()
        if not so_active:
            so_active = self.hamiltonian.get_spin_orbitals()
        if not so_active:
            so_active = self.n_qubits
        M_raw = max(0, int(so_active) // 2)
        self.M: int = max(1, min(M_raw, self.n_qubits // 2))

        ne_act = self.hamiltonian.get_active_electrons()
        if not ne_act:
            ne_act = self.hamiltonian.get_electrons()
        self.n_elec: int = int(ne_act) if ne_act is not None else 0

        # Blocks
        self.L: int = max(1, int(L))

        # Distance bins (ring distances)
        dmax = max(1, self.M // 2)
        if jastrow_distances is None:
            D = [1, 2] if self.M >= 3 else [1]
            if self.M >= 6 and 3 <= dmax:
                D.append(3)
        else:
            D = [d for d in jastrow_distances if 1 <= d <= dmax]
            if not D:
                D = [1]
        self.D: List[int] = D

        if pair_distances is None:
            D_pair = [1]
            if self.M >= 6 and 2 <= dmax:
                D_pair.append(2)
        else:
            D_pair = [d for d in pair_distances if 1 <= d <= dmax]
            if not D_pair:
                D_pair = [1]
        self.D_pair: List[int] = D_pair

        # Skip-2 activation
        if enable_skip2 is None:
            self.enable_skip2: bool = self.M >= 6
        else:
            self.enable_skip2 = bool(enable_skip2)

        # Ranked extra geminals
        self.use_ranked_geminals: bool = bool(use_ranked_geminals)
        self.ranked_fraction: float = max(0.0, float(ranked_fraction))

        # Build topology
        self._build_topology()

        # Parameter counts per block
        self.phi_count = self.M                     # D_z
        self.lambda_count = len(self.D)             # J
        self.u_count = self.M                       # low-rank ring geminal parameters u_p
        self.gamma2_count = 2 if self.enable_skip2 else 0
        self.theta_count = len(self.D_pair)         # pair-doubles
        self.kappa_count = len(self.D)              # correlated hopping
        m_extra = len(self.extra_edges) if (self.use_ranked_geminals and self.extra_edges) else 0
        self.eta_count = m_extra                    # optional ranked geminals

        self.params_per_block = (
            self.phi_count
            + self.lambda_count
            + self.u_count
            + self.gamma2_count
            + self.theta_count
            + self.kappa_count
            + self.eta_count
        )
        self.n_params = self.params_per_block * self.L

    # --------------------------- Helpers ---------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _ring_distance(self, p: int, q: int) -> int:
        M = self.M
        d = abs(q - p) % M
        return min(d, M - d)

    def _pair_iter(self) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for p in range(self.M):
            for q in range(p + 1, self.M):
                out.append((p, q))
        return out

    def _build_topology(self) -> None:
        M = self.M
        # Two disjoint ring matchings
        edges_even: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, max(0, M - 1), 2)]
        edges_odd: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, max(0, M - 1), 2)]
        if M % 2 == 0 and M >= 2:
            edges_odd.append((M - 1, 0))
        self.ring_edges_even = edges_even
        self.ring_edges_odd = edges_odd

        # Skip-2 matchings (non-wrapping to keep disjointness)
        skip2_even: List[Tuple[int, int]] = [(i, i + 2) for i in range(0, max(0, M - 2), 2) if i + 2 < M]
        skip2_odd: List[Tuple[int, int]] = [(i, i + 2) for i in range(1, max(0, M - 2), 2) if i + 2 < M]
        self.skip2_even = skip2_even
        self.skip2_odd = skip2_odd

        # Distance-binned pairs
        self.pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
        for (p, q) in self._pair_iter():
            d = self._ring_distance(p, q)
            self.pairs_by_d.setdefault(d, []).append((p, q))

        # Ranked extra geminals: simple heuristic selection excluding ring and skip-2 edges
        existing = set(self.ring_edges_even + self.ring_edges_odd + self.skip2_even + self.skip2_odd)
        candidates: List[Tuple[int, int]] = []
        for d in range(2, max(2, M)):
            for (p, q) in self.pairs_by_d.get(d, []):
                if (p, q) not in existing:
                    candidates.append((p, q))
        m_extra = int(round(self.ranked_fraction * M)) if self.ranked_fraction > 0 else 0
        self.extra_edges: List[Tuple[int, int]] = candidates[:m_extra] if m_extra > 0 else []

    # --------------------------- State prep ---------------------------
    def _prepare_hf(self) -> None:
        # Hartree-Fock reference (paired filling)
        n_pairs = max(0, min(self.M, self.n_elec // 2))
        occ = [0] * self.n_qubits
        for k in range(n_pairs):
            a = self._alpha(k)
            b = self._beta(k)
            if a < self.n_qubits:
                occ[a] = 1
            if b < self.n_qubits:
                occ[b] = 1
        if self.n_elec % 2 == 1 and (self._alpha(n_pairs) < self.n_qubits):
            occ[self._alpha(n_pairs)] = 1
        qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

    # --------------------------- Primitives ---------------------------
    def _apply_Dz(self, phi: List[float]) -> None:
        for p in range(self.M):
            ang = phi[p]
            qml.RZ(phi=ang, wires=self._alpha(p))
            qml.RZ(phi=ang, wires=self._beta(p))

    def _apply_J(self, lam: List[float], scale: float) -> None:
        # For each distance bin, apply four ZZ terms per spatial-pair
        for i_d, d in enumerate(self.D):
            lam_eff = scale * lam[i_d]
            for (p, q) in self.pairs_by_d.get(d, []):
                for (wp, wq) in [
                    (self._alpha(p), self._alpha(q)),
                    (self._alpha(p), self._beta(q)),
                    (self._beta(p), self._alpha(q)),
                    (self._beta(p), self._beta(q)),
                ]:
                    qml.IsingZZ(phi=lam_eff / 2.0, wires=[wp, wq])

    def _apply_geminals_lr_on_edge(self, p: int, q: int, u: List[float], scale: float) -> None:
        angle = scale * (u[p] + u[q])
        # alpha channel
        w1, w2 = self._alpha(p), self._alpha(q)
        lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
        qml.FermionicSingleExcitation(weight=angle, wires=list(range(lo, hi + 1)))
        # beta channel
        w1, w2 = self._beta(p), self._beta(q)
        lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
        qml.FermionicSingleExcitation(weight=angle, wires=list(range(lo, hi + 1)))

    def _apply_gem_ring_lr(self, u: List[float], scale: float) -> None:
        # even matching then odd matching
        for (p, q) in self.ring_edges_even:
            self._apply_geminals_lr_on_edge(p, q, u, scale)
        for (p, q) in self.ring_edges_odd:
            self._apply_geminals_lr_on_edge(p, q, u, scale)

    def _apply_gem_skip2(self, gamma2_even: float, gamma2_odd: float, scale: float) -> None:
        for (p, q) in self.skip2_even:
            # alpha and beta channels
            ang = scale * gamma2_even
            # alpha
            w1, w2 = self._alpha(p), self._alpha(q)
            lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
            qml.FermionicSingleExcitation(weight=ang, wires=list(range(lo, hi + 1)))
            # beta
            w1, w2 = self._beta(p), self._beta(q)
            lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
            qml.FermionicSingleExcitation(weight=ang, wires=list(range(lo, hi + 1)))
        for (p, q) in self.skip2_odd:
            ang = scale * gamma2_odd
            w1, w2 = self._alpha(p), self._alpha(q)
            lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
            qml.FermionicSingleExcitation(weight=ang, wires=list(range(lo, hi + 1)))
            w1, w2 = self._beta(p), self._beta(q)
            lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
            qml.FermionicSingleExcitation(weight=ang, wires=list(range(lo, hi + 1)))

    def _apply_ch(self, kappa: List[float], scale: float) -> None:
        for i_d, d in enumerate(self.D):
            kap = scale * kappa[i_d]
            for (p, q) in self.pairs_by_d.get(d, []):
                # alpha conditioned on beta
                qml.PauliRot(theta=kap, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)], pauli_word="XXZZ")
                qml.PauliRot(theta=kap, wires=[self._alpha(p), self._alpha(q), self._beta(p), self._beta(q)], pauli_word="YYZZ")
                # beta conditioned on alpha
                qml.PauliRot(theta=kap, wires=[self._beta(p), self._beta(q), self._alpha(p), self._alpha(q)], pauli_word="XXZZ")
                qml.PauliRot(theta=kap, wires=[self._beta(p), self._beta(q), self._alpha(p), self._alpha(q)], pauli_word="YYZZ")

    def _apply_pair2(self, theta: List[float], scale: float) -> None:
        for i_d, d in enumerate(self.D_pair):
            ang = scale * theta[i_d]
            for (p, q) in self.pairs_by_d.get(d, []):
                qml.FermionicDoubleExcitation(
                    weight=ang,
                    wires1=[self._alpha(p), self._beta(p)],
                    wires2=[self._alpha(q), self._beta(q)],
                )

    def _apply_ranked_gem(self, eta: List[float], scale: float) -> None:
        for i, (p, q) in enumerate(self.extra_edges):
            ang = scale * eta[i]
            # alpha
            w1, w2 = self._alpha(p), self._alpha(q)
            lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
            qml.FermionicSingleExcitation(weight=ang, wires=list(range(lo, hi + 1)))
            # beta
            w1, w2 = self._beta(p), self._beta(q)
            lo, hi = (w1, w2) if w1 <= w2 else (w2, w1)
            qml.FermionicSingleExcitation(weight=ang, wires=list(range(lo, hi + 1)))

    # --------------------------- Circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ERGD-P2CH-LR-S2J ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Reference state
        self._prepare_hf()
        if self.M <= 0 or self.n_qubits < 2:
            return

        offset = 0
        for _ in range(self.L):
            # Extract parameters (do not modify params)
            phi = [params[offset + i] for i in range(self.phi_count)]
            offset += self.phi_count

            lam = [params[offset + i] for i in range(self.lambda_count)]
            offset += self.lambda_count

            u = [params[offset + i] for i in range(self.u_count)]
            offset += self.u_count

            if self.gamma2_count == 2:
                gamma2_even = params[offset + 0]
                gamma2_odd = params[offset + 1]
            else:
                gamma2_even = 0.0
                gamma2_odd = 0.0
            offset += self.gamma2_count

            theta = [params[offset + i] for i in range(self.theta_count)] if self.theta_count > 0 else []
            offset += self.theta_count

            kappa = [params[offset + i] for i in range(self.kappa_count)] if self.kappa_count > 0 else []
            offset += self.kappa_count

            eta = [params[offset + i] for i in range(self.eta_count)] if self.eta_count > 0 else []
            offset += self.eta_count

            # Block: D_z · J(λ/4)
            self._apply_Dz(phi)
            self._apply_J(lam, scale=0.25)

            # First half: 1/2 factors via scale=0.5
            if self.theta_count > 0:
                self._apply_pair2(theta, scale=0.5)
            self._apply_gem_ring_lr(u, scale=0.5)
            if self.eta_count > 0:
                self._apply_ranked_gem(eta, scale=0.5)
            if self.kappa_count > 0:
                self._apply_ch(kappa, scale=0.5)
            if self.enable_skip2 and (self.skip2_even or self.skip2_odd):
                self._apply_gem_skip2(gamma2_even, gamma2_odd, scale=0.5)

            # Middle J: J(λ/2)
            self._apply_J(lam, scale=0.5)

            # Second half (reversed):
            if self.enable_skip2 and (self.skip2_even or self.skip2_odd):
                self._apply_gem_skip2(gamma2_even, gamma2_odd, scale=0.5)
            if self.kappa_count > 0:
                self._apply_ch(kappa, scale=0.5)
            self._apply_gem_ring_lr(u, scale=0.5)
            if self.eta_count > 0:
                self._apply_ranked_gem(eta, scale=0.5)
            if self.theta_count > 0:
                self._apply_pair2(theta, scale=0.5)

            # Final J: J(λ/4)
            self._apply_J(lam, scale=0.25)
