from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress known NumPy 2.0 deprecation warnings originating from array subclasses
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class GRingS2StarMEXRwOVSJtail(BaseVQEAnsatz):
    """GRing‑S2StarME‑XRw‑OV‑SJtail ansatz.

    Global Ring (per-edge gamma) + Skip-2 + Weighted Cross-Ring booster + Star Micro-Echo + OO/VV,
    with split two-body J and tail four-Z. Device- and size-adaptive.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of repeated blocks. Default 2
        s_frac (float, optional): scale for star micro-echo internal J, lambda_s = s_frac * lambda. Default 0.25
        enable_skip2 (Optional[bool], optional): enable skip-2 edges; if None enable when M >= 6. Default None
        enable_bin3 (Optional[bool], optional): include distance-3 bin for J/CH; if None enable when M >= 10. Default None
        enable_pair_bin2 (Optional[bool], optional): include distance-2 for pair-double; if None enable when M >= 8. Default None
        enable_pairpair_bin2 (Optional[bool], optional): include distance-2 for four-Z tail; if None enable when M >= 10. Default None
        cross_K (Optional[int], optional): number of cross-ring booster edges; if None, floor(0.5*M). Default None
        cross_degree_cap (int, optional): per-vertex degree cap in S_cross selection. Default 2

    Notes:
        - Qubit mapping assumes interleaved spin-orbitals: wires = [pα, pβ] for p=0..M-1.
        - Closed-shell HF reference is prepared automatically from electron count.
        - All trainable parameters are passed in via `params` at call time; this class only computes structure.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        s_frac: float = 0.25,
        enable_skip2: Optional[bool] = None,
        enable_bin3: Optional[bool] = None,
        enable_pair_bin2: Optional[bool] = None,
        enable_pairpair_bin2: Optional[bool] = None,
        cross_K: Optional[int] = None,
        cross_degree_cap: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.L = max(1, int(L))
        self.s_frac = float(s_frac)
        self.cross_degree_cap = max(1, int(cross_degree_cap))

        # Derived sizes
        self.M = max(1, self.n_qubits // 2)  # number of spatial orbitals
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Electron partition (closed-shell)
        self.n_elec = int(self.hamiltonian.get_electrons())
        self.occ = max(0, min(self.M, self.n_elec // 2))
        self.virt_start = self.occ

        # Auto toggles
        self.enable_skip2 = bool(self.M >= 6) if enable_skip2 is None else bool(enable_skip2)
        self.enable_bin3 = bool(self.M >= 10) if enable_bin3 is None else bool(enable_bin3)
        self.enable_pair_bin2 = bool(self.M >= 8) if enable_pair_bin2 is None else bool(enable_pair_bin2)
        self.enable_pairpair_bin2 = (
            bool(self.M >= 10) if enable_pairpair_bin2 is None else bool(enable_pairpair_bin2)
        )

        # Ring order and helpers
        def ring_dist(p: int, q: int) -> int:
            if self.M <= 1:
                return 0
            d = abs(p - q)
            return min(d, self.M - d)

        self._ring_dist = ring_dist

        # Build ring edges and two disjoint matchings
        self.ring_edges: List[Tuple[int, int]] = []
        self.ring_even_matching: List[Tuple[int, int]] = []
        self.ring_odd_matching: List[Tuple[int, int]] = []
        if self.M == 1:
            pass
        elif self.M == 2:
            self.ring_edges = [(0, 1)]
            self.ring_even_matching = [(0, 1)]
            self.ring_odd_matching = []
        else:
            for p in range(self.M):
                q = (p + 1) % self.M
                self.ring_edges.append((p, q))
                if p % 2 == 0:
                    self.ring_even_matching.append((p, q))
                else:
                    self.ring_odd_matching.append((p, q))

        # Skip-2 matchings
        self.skip2_even: List[Tuple[int, int]] = []
        self.skip2_odd: List[Tuple[int, int]] = []
        if self.enable_skip2 and self.M >= 4:
            seen = set()
            for p in range(self.M):
                q = (p + 2) % self.M
                if p == q:
                    continue
                k = tuple(sorted((p, q)))
                if k in seen:
                    continue
                seen.add(k)
                if p % 2 == 0:
                    self.skip2_even.append((p, q))
                else:
                    self.skip2_odd.append((p, q))

        # Bins for J and CH
        self.bins_D: List[int] = [1, 2] + ([3] if self.enable_bin3 else [])
        self.D_pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.bins_D}
        for p in range(self.M):
            for q in range(p + 1, self.M):
                d = self._ring_dist(p, q)
                if d in self.D_pairs:
                    self.D_pairs[d].append((p, q))

        # Bins for pair-double and four-Z tail
        self.bins_Dpair: List[int] = [1] + ([2] if self.enable_pair_bin2 else [])
        self.bins_Dpp: List[int] = [1] + ([2] if self.enable_pairpair_bin2 else [])
        self.Dpair_pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.bins_Dpair}
        for p in range(0, self.occ):
            for q in range(self.virt_start, self.M):
                d = self._ring_dist(p, q)
                if d in self.Dpair_pairs:
                    self.Dpair_pairs[d].append((p, q))
        self.Dpp_pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.bins_Dpp}
        for p in range(self.M):
            for q in range(p + 1, self.M):
                d = self._ring_dist(p, q)
                if d in self.Dpp_pairs:
                    self.Dpp_pairs[d].append((p, q))

        # Star hubs (heuristic: maximally separated)
        self.h1 = 0
        self.h2 = (self.M // 2) % self.M if self.M > 1 else 0
        self.star_hubs = (self.h1, self.h2)

        # OV matchings (nearest-neighbor inside occupied and virtual regions)
        self.M_O: List[Tuple[int, int]] = []
        for i in range(0, max(0, self.occ - 1), 2):
            self.M_O.append((i, i + 1))
        self.M_V: List[Tuple[int, int]] = []
        if self.virt_start < self.M:
            for i in range(self.virt_start, self.M - 1, 2):
                self.M_V.append((i, i + 1))

        # Cross-ring booster S_cross with degree cap and static weights in [0,1]
        ring_set = {frozenset(e) for e in self.ring_edges}
        skip2_set = {frozenset(e) for e in (self.skip2_even + self.skip2_odd)}
        star_set = set()
        for q in range(self.M):
            if q != self.h1:
                star_set.add(frozenset((self.h1, q)))
            if q != self.h2:
                star_set.add(frozenset((self.h2, q)))
        cross_candidates: List[Tuple[int, int]] = []
        for p in range(self.M):
            for q in range(p + 1, self.M):
                k = frozenset((p, q))
                if k in ring_set or k in skip2_set or k in star_set:
                    continue
                cross_candidates.append((p, q))
        # Prefer longer ring distance (proxy for |F| when integrals unavailable)
        cross_candidates.sort(key=lambda pq: self._ring_dist(pq[0], pq[1]), reverse=True)
        K = (self.M // 2) if cross_K is None else max(0, int(cross_K))
        deg: Dict[int, int] = {i: 0 for i in range(self.M)}
        selected: List[Tuple[int, int]] = []
        for (p, q) in cross_candidates:
            if len(selected) >= K:
                break
            if deg[p] >= self.cross_degree_cap or deg[q] >= self.cross_degree_cap:
                continue
            selected.append((p, q))
            deg[p] += 1
            deg[q] += 1
        self.S_cross: List[Tuple[int, int]] = selected
        # Static weights w_{pq} ∈ [0,1], normalized by max distance among selected
        if len(self.S_cross) > 0:
            maxd = max(self._ring_dist(p, q) for (p, q) in self.S_cross)
            maxd = max(1, maxd)
            self.cross_weights: List[float] = [self._ring_dist(p, q) / maxd for (p, q) in self.S_cross]
        else:
            self.cross_weights = []

        # Parameter counts per block
        n_phi = self.M
        n_lambda = len(self.bins_D)
        n_chi = len(self.bins_Dpp)
        n_gamma_ring = len(self.ring_edges)
        n_gamma2 = 2
        n_alpha = 2
        n_delta = 1
        n_theta = len(self.bins_Dpair)
        n_kappa = len(self.bins_D)
        n_rhos = 2

        self._sizes = {
            "phi": n_phi,
            "lambda": n_lambda,
            "chi": n_chi,
            "gamma_ring": n_gamma_ring,
            "gamma2": n_gamma2,
            "alpha": n_alpha,
            "delta": n_delta,
            "theta": n_theta,
            "kappa": n_kappa,
            "rhos": n_rhos,
        }
        self._per_block = (
            n_phi
            + n_lambda
            + n_chi
            + n_gamma_ring
            + n_gamma2
            + n_alpha
            + n_delta
            + n_theta
            + n_kappa
            + n_rhos
        )
        self.n_params = self.L * self._per_block

    # ---- Helper gates ----
    def _apply_Dz(self, phi_vec) -> None:
        for p in range(self.M):
            qa = self._alpha(p)
            qb = self._beta(p)
            qml.RZ(phi=phi_vec[p], wires=qa)
            qml.RZ(phi=phi_vec[p], wires=qb)

    def _apply_ZZ_sum_on_pair(self, p: int, q: int, lam: float) -> None:
        # exp(-i lam/4 (Z_a+Z_b)(Z_c+Z_d)) compiled to four IsingZZ with phi = lam/2
        a = self._alpha(p)
        b = self._beta(p)
        c = self._alpha(q)
        d = self._beta(q)
        ang = lam / 2.0
        qml.IsingZZ(phi=ang, wires=[a, c])
        qml.IsingZZ(phi=ang, wires=[a, d])
        qml.IsingZZ(phi=ang, wires=[b, c])
        qml.IsingZZ(phi=ang, wires=[b, d])

    def _apply_J(self, lambda_vec, scale: float) -> None:
        for i, d in enumerate(self.bins_D):
            lam = scale * lambda_vec[i]
            for (p, q) in self.D_pairs[d]:
                self._apply_ZZ_sum_on_pair(p, q, lam)

    def _apply_J_pair_tail(self, chi_vec) -> None:
        # exp(-i chi Z_pα Z_pβ Z_qα Z_qβ) via parity to last wire (wd)
        for i, d in enumerate(self.bins_Dpp):
            chi = chi_vec[i]
            for (p, q) in self.Dpp_pairs[d]:
                wa = self._alpha(p)
                wb = self._beta(p)
                wc = self._alpha(q)
                wd = self._beta(q)
                qml.CNOT(wires=[wa, wd])
                qml.CNOT(wires=[wb, wd])
                qml.CNOT(wires=[wc, wd])
                qml.RZ(phi=2.0 * chi, wires=wd)
                qml.CNOT(wires=[wc, wd])
                qml.CNOT(wires=[wb, wd])
                qml.CNOT(wires=[wa, wd])

    def _apply_gem_edges(self, edges: List[Tuple[int, int]], angle) -> None:
        for (p, q) in edges:
            qa = self._alpha(p)
            qb = self._alpha(q)
            qml.IsingXX(phi=angle, wires=[qa, qb])
            qml.IsingYY(phi=angle, wires=[qa, qb])
            ra = self._beta(p)
            rb = self._beta(q)
            qml.IsingXX(phi=angle, wires=[ra, rb])
            qml.IsingYY(phi=angle, wires=[ra, rb])

    def _apply_gem_ring(self, gamma_vec, scale: float) -> None:
        if len(self.ring_edges) == 0:
            return
        # even matching
        for (p, q) in self.ring_even_matching:
            # map (p,q) to index in ring_edges
            try:
                idx = self.ring_edges.index((p, q))
            except ValueError:
                idx = self.ring_edges.index((q, p))
            angle = scale * gamma_vec[idx]
            self._apply_gem_edges([(p, q)], angle)
        # odd matching
        for (p, q) in self.ring_odd_matching:
            try:
                idx = self.ring_edges.index((p, q))
            except ValueError:
                idx = self.ring_edges.index((q, p))
            angle = scale * gamma_vec[idx]
            self._apply_gem_edges([(p, q)], angle)

    def _apply_skip2(self, gamma2_e, gamma2_o, scale: float) -> None:
        if not self.enable_skip2:
            return
        if len(self.skip2_even) > 0:
            self._apply_gem_edges(self.skip2_even, scale * gamma2_e)
        if len(self.skip2_odd) > 0:
            self._apply_gem_edges(self.skip2_odd, scale * gamma2_o)

    def _apply_star(self, alpha_h1, alpha_h2, scale: float) -> None:
        a1 = scale * alpha_h1
        a2 = scale * alpha_h2
        for q in range(self.M):
            if q != self.h1:
                self._apply_gem_edges([(self.h1, q)], a1)
            if q != self.h2:
                self._apply_gem_edges([(self.h2, q)], a2)

    def _apply_starME(self, alpha_vec, lambda_vec, alpha_scale: float) -> None:
        import pennylane.numpy as qnp
        import pennylane.math as qmath

        lam_arr = qnp.array(lambda_vec)
        if lam_arr.size > 0:
            max_abs = qnp.max(qnp.abs(lam_arr))
            l2 = qnp.linalg.norm(lam_arr)
            # s_eff = min(self.s_frac, 0.5 * max_abs / max(1.0, l2)) with tensor-safe ops
            s_eff = qmath.minimum(self.s_frac, 0.5 * max_abs / qmath.maximum(1.0, l2))
        else:
            s_eff = self.s_frac
        lambda_s = lam_arr * s_eff

        a1 = alpha_vec[0]
        a2 = alpha_vec[1]
        self._apply_star(a1, a2, 0.5 * alpha_scale)
        self._apply_J(lambda_s, scale=0.5)
        self._apply_star(-a1, -a2, 1.0 * alpha_scale)
        self._apply_J(lambda_s, scale=0.5)
        self._apply_star(a1, a2, 0.5 * alpha_scale)

    def _apply_cross_weighted(self, delta, scale: float) -> None:
        if len(self.S_cross) == 0:
            return
        ang = delta * scale
        for (w, (p, q)) in zip(self.cross_weights, self.S_cross):
            self._apply_gem_edges([(p, q)], ang * w)

    def _apply_pair2(self, theta_vec, scale: float) -> None:
        for i, d in enumerate(self.bins_Dpair):
            th = scale * theta_vec[i]
            for (p, q) in self.Dpair_pairs[d]:
                wires1 = [self._alpha(p), self._beta(p)]
                wires2 = [self._alpha(q), self._beta(q)]
                qml.FermionicDoubleExcitation(weight=th, wires1=wires1, wires2=wires2)

    def _apply_ch(self, kappa_vec, scale: float) -> None:
        # Parity-controlled iSWAP-like (RXX+RYY) via CZ attachments
        for i, d in enumerate(self.bins_D):
            kappa = scale * kappa_vec[i]
            for (p, q) in self.D_pairs[d]:
                pa = self._alpha(p)
                qa = self._alpha(q)
                pb = self._beta(p)
                qb = self._beta(q)
                # alpha-alpha controlled by beta-beta
                qml.CZ(wires=[pb, pa])
                qml.CZ(wires=[qb, pa])
                qml.IsingXX(phi=kappa, wires=[pa, qa])
                qml.IsingYY(phi=kappa, wires=[pa, qa])
                qml.CZ(wires=[qb, pa])
                qml.CZ(wires=[pb, pa])
                # beta-beta controlled by alpha-alpha
                qml.CZ(wires=[pa, pb])
                qml.CZ(wires=[qa, pb])
                qml.IsingXX(phi=kappa, wires=[pb, qb])
                qml.IsingYY(phi=kappa, wires=[pb, qb])
                qml.CZ(wires=[qa, pb])
                qml.CZ(wires=[pa, pb])

    # ---- Circuit ----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the GRing‑S2StarME‑XRw‑OV‑SJtail ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter array of shape (n_params,)
        """
        # Prepare closed-shell HF reference
        n_fill = max(0, min(self.n_qubits, self.n_elec))
        for w in range(n_fill):
            qml.X(wires=w)

        # Sizes
        n_phi = self._sizes["phi"]
        n_lambda = self._sizes["lambda"]
        n_chi = self._sizes["chi"]
        n_gamma_ring = self._sizes["gamma_ring"]
        n_gamma2 = self._sizes["gamma2"]
        n_alpha = self._sizes["alpha"]
        n_delta = self._sizes["delta"]
        n_theta = self._sizes["theta"]
        n_kappa = self._sizes["kappa"]
        n_rhos = self._sizes["rhos"]
        per_block = self._per_block

        for b in range(self.L):
            base = b * per_block
            idx = base

            phi_vec = params[idx : idx + n_phi]
            idx += n_phi
            lambda_vec = params[idx : idx + n_lambda]
            idx += n_lambda
            chi_vec = params[idx : idx + n_chi]
            idx += n_chi
            gamma_ring_vec = params[idx : idx + n_gamma_ring]
            idx += n_gamma_ring
            gamma2_e = params[idx]
            gamma2_o = params[idx + 1]
            idx += n_gamma2
            alpha_vec = params[idx : idx + n_alpha]
            idx += n_alpha
            delta = params[idx]
            idx += n_delta
            theta_vec = params[idx : idx + n_theta]
            idx += n_theta
            kappa_vec = params[idx : idx + n_kappa]
            idx += n_kappa
            rho_O = params[idx]
            rho_V = params[idx + 1]
            # idx += n_rhos

            # Block layout (OV preconditioner outside the echo)
            # D_z(φ)
            self._apply_Dz(phi_vec)
            # U_OV(ρ_O, ρ_V)
            if len(self.M_O) > 0:
                self._apply_gem_edges(self.M_O, rho_O)
            if len(self.M_V) > 0:
                self._apply_gem_edges(self.M_V, rho_V)
            # J(λ/4)
            self._apply_J(lambda_vec, scale=0.25)

            # Forward half-echo cluster
            self._apply_pair2(theta_vec, scale=0.5)
            self._apply_gem_ring(gamma_ring_vec, scale=0.5)
            self._apply_ch(kappa_vec, scale=0.5)
            self._apply_skip2(gamma2_e, gamma2_o, scale=0.5)
            self._apply_starME(alpha_vec, lambda_vec, alpha_scale=0.5)
            self._apply_cross_weighted(delta, scale=0.5)

            # J(λ/2)
            self._apply_J(lambda_vec, scale=0.5)

            # Backward half-echo cluster (reverse order)
            self._apply_cross_weighted(delta, scale=0.5)
            self._apply_starME(alpha_vec, lambda_vec, alpha_scale=0.5)
            self._apply_skip2(gamma2_e, gamma2_o, scale=0.5)
            self._apply_ch(kappa_vec, scale=0.5)
            self._apply_gem_ring(gamma_ring_vec, scale=0.5)
            self._apply_pair2(theta_vec, scale=0.5)

            # J(λ/4) · J_pair(χ)
            self._apply_J(lambda_vec, scale=0.25)
            self._apply_J_pair_tail(chi_vec)
