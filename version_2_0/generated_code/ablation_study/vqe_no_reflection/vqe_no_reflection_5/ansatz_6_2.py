from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as _np
import pennylane.numpy as qnp
import warnings as _warnings

# Suppress NumPy 2.0 __array_wrap__ deprecation warnings from underlying deps
_warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
)


class AGPAMHPFAnsatz(BaseVQEAnsatz):
    """Restored AGP Core + Alternating‑Matching Hybrid and Parameter Floors (AGP‑AMH‑PF).

    Per layer U^(ℓ) = U_XY_B^(ℓ) · U_XY_A^(ℓ) · U_hyb^(ℓ) · U_ZZ^(ℓ) · U_pair^(ℓ), applied right-to-left.

    Defaults are auto-derived from Hamiltonian sizes while respecting parameter floors.

    Args:
        device: Backend device wrapper.
        hamiltonian: Molecular Hamiltonian (only get_* methods are used).
        L: Number of macro-layers. If None, set to 2, or 3 if hybrid is active and N_spatial>=6.
        rank_geminal: Low-rank R_g for AGP modes. If None, auto by >=95% trace with floors (clip to [1,4], >=3 if N_spatial>=8).
        rank_xy_spectral: Rank R for XY_A spectral modes. If None, auto by >=95% spectral energy with floors.
        bins_zz: B for ZZ Jastrow features. If None, B = max(4, min(5, ceil(sqrt(N_spatial)))) (floor B>=4 if N_spatial>=8).
        bins_xyB: M for XY_B feature-binned XY. If None, M = min(6, ceil(log2 N_spatial)).
        window_fraction: Fraction of spatial orbitals around Fermi used to build hybrid candidates (default 0.25).
        seed: RNG seed for deterministic tie-breaking (default 7).
        use_active_space: Prefer active-space sizes when available (default True).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        rank_geminal: int | None = None,
        rank_xy_spectral: int | None = None,
        bins_zz: int | None = None,
        bins_xyB: int | None = None,
        window_fraction: float | None = 0.25,
        seed: int | None = 7,
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes strictly via allowed API
        n_spin_all = (
            self.hamiltonian.get_active_spin_orbitals()
            if use_active_space and self.hamiltonian.get_active_spin_orbitals() > 0
            else self.hamiltonian.get_spin_orbitals()
        )
        n_elec_all = (
            self.hamiltonian.get_active_electrons()
            if use_active_space and self.hamiltonian.get_active_electrons() > 0
            else self.hamiltonian.get_electrons()
        )
        n_qubits_min = self.hamiltonian.get_n_qubits()

        if n_spin_all <= 0:
            n_spin_all = max(n_qubits_min, 2)

        self.n_qubits = n_spin_all
        self.n_spin = n_spin_all
        self.n_spatial = max(self.n_spin // 2, 1)
        self.alpha_offset = 0
        self.beta_offset = self.n_spatial

        self.n_electrons = max(int(n_elec_all), 0)
        self.n_occ_spatial = max(self.n_electrons // 2, 0)

        self._rng = _np.random.default_rng(seed if seed is not None else 7)

        # ---------------- Proxies for mode/feature construction ----------------
        # Pair proxy M_pair over spatial orbitals
        M_pair = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p != q:
                    M_pair[p, q] = 1.0 / (1.0 + abs(p - q))

        # Fock-like |F| proxy (symmetric decay with distance)
        F_abs = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for i in range(self.n_spatial):
            for j in range(self.n_spatial):
                if i != j:
                    F_abs[i, j] = 1.0 / (1.2 + abs(i - j)) ** 1.5

        # Geminal modes u_k: eigenvectors of M_pair
        if self.n_spatial > 1:
            eg_vals, eg_vecs = _np.linalg.eigh((M_pair + M_pair.T) * 0.5)
            order = _np.argsort(eg_vals)[::-1]
            eg_vals = eg_vals[order]
            eg_vecs = eg_vecs[:, order]
        else:
            eg_vals = _np.array([0.0])
            eg_vecs = _np.ones((self.n_spatial, 1))

        trace_pos = max(float(_np.sum(_np.clip(eg_vals, 0.0, None))), 1e-12)
        cum = _np.cumsum(_np.clip(eg_vals, 0.0, None)) / trace_pos
        auto_Rg = 1
        for k in range(len(cum)):
            if cum[k] >= 0.95:
                auto_Rg = k + 1
                break
        auto_Rg = int(_np.clip(auto_Rg, 2 if self.n_spatial >= 2 else 1, 4))
        if self.n_spatial >= 8:
            auto_Rg = max(auto_Rg, 3)
        self.R_g = int(rank_geminal) if rank_geminal is not None else auto_Rg
        self.R_g = max(1, min(self.R_g, self.n_spatial))
        self.u_modes = qnp.array(eg_vecs[:, : self.R_g].T)  # (R_g, n_spatial)

        # XY_A spectral rank from F_abs
        if self.n_spatial > 1:
            sf_vals, sf_vecs = _np.linalg.eigh((F_abs + F_abs.T) * 0.5)
            orderf = _np.argsort(sf_vals)[::-1]
            sf_vals = sf_vals[orderf]
            sf_vecs = sf_vecs[:, orderf]
        else:
            sf_vals = _np.array([0.0])
            sf_vecs = _np.ones((self.n_spatial, 1))

        energy_pos = max(float(_np.sum(_np.clip(sf_vals, 0.0, None))), 1e-12)
        cumf = _np.cumsum(_np.clip(sf_vals, 0.0, None)) / energy_pos
        auto_R = 1
        for k in range(len(cumf)):
            if cumf[k] >= 0.95:
                auto_R = k + 1
                break
        spectrum_flat = False
        if sf_vals.size >= 3 and float(sf_vals[0]) > 1e-12:
            sR = float(sf_vals[min(auto_R - 1, sf_vals.size - 1)])
            spectrum_flat = (sR / float(sf_vals[0])) > 0.6
        if self.n_spatial >= 8 and spectrum_flat:
            auto_R = max(auto_R, 3)
        self.R_xy = int(rank_xy_spectral) if rank_xy_spectral is not None else int(auto_R)
        self.R_xy = max(1, min(self.R_xy, self.n_spatial))

        # Precompute XY_A pair bases W_k(u,v) = v_k(u)v_k(v), zero diag
        W_list = []
        for k in range(self.R_xy):
            vk = sf_vecs[:, k]
            Wk = _np.outer(vk, vk)
            _np.fill_diagonal(Wk, 0.0)
            W_list.append(Wk)
        self.W_xyA = qnp.array(W_list) if len(W_list) > 0 else qnp.zeros((0, self.n_spatial, self.n_spatial))

        # ZZ feature bins B
        default_B = int(_np.ceil(_np.sqrt(self.n_spatial)))
        default_B = int(_np.clip(default_B, 1, 5))
        if self.n_spatial >= 8:
            default_B = max(default_B, 4)
        self.B_zz = int(bins_zz) if bins_zz is not None else max(1, default_B)

        # XY_B bins M
        default_M = int(_np.ceil(_np.log2(max(self.n_spatial, 2))))
        default_M = int(_np.clip(default_M, 1, 6))
        self.M_xyB = int(bins_xyB) if bins_xyB is not None else max(1, default_M)

        # Distance-based Gaussian features for ZZ and XY_B
        dmax = max(self.n_spatial - 1, 1)
        centers_zz = _np.linspace(1.0, float(dmax), num=self.B_zz)
        centers_xyB = _np.linspace(1.0, float(dmax), num=self.M_xyB)
        sigma_zz = max(self.n_spatial / 6.0, 1.0)
        sigma_xyB = max(self.n_spatial / 6.0, 1.0)

        # ZZ features over spin-orbital pairs
        zz_feats = _np.zeros((self.B_zz, self.n_spin, self.n_spin), dtype=float)
        for u in range(self.n_spin):
            pu = u % self.n_spatial
            for v in range(self.n_spin):
                if u == v:
                    continue
                pv = v % self.n_spatial
                d = abs(pu - pv)
                for b, c in enumerate(centers_zz):
                    zz_feats[b, u, v] = _np.exp(-0.5 * ((d - c) / sigma_zz) ** 2)
        for b in range(self.B_zz):
            zz_feats[b] = (zz_feats[b] + zz_feats[b].T) * 0.5
            _np.fill_diagonal(zz_feats[b], 0.0)
        self.ZZ_features = qnp.array(zz_feats)

        # XY_B features over spatial pairs
        xyb_feats = _np.zeros((self.M_xyB, self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    continue
                d = abs(p - q)
                for m, c in enumerate(centers_xyB):
                    xyb_feats[m, p, q] = _np.exp(-0.5 * ((d - c) / sigma_xyB) ** 2)
        for m in range(self.M_xyB):
            xyb_feats[m] = (xyb_feats[m] + xyb_feats[m].T) * 0.5
            _np.fill_diagonal(xyb_feats[m], 0.0)
        self.XYB_features = qnp.array(xyb_feats)

        # ---------------- Alternating-match hybrid construction ----------------
        frac = float(0.25 if window_fraction is None else window_fraction)
        frac = float(_np.clip(frac, 0.05, 0.5))
        window = max(2, int(_np.ceil(self.n_spatial * frac)))
        homo = max(self.n_occ_spatial - 1, 0)
        lumo = min(self.n_occ_spatial, self.n_spatial - 1)
        lo = max(0, min(homo, lumo) - window // 2)
        hi = min(self.n_spatial - 1, max(homo, lumo) + window // 2)
        C = list(range(lo, hi + 1))

        # Build a sequence of greedy maximum-weight matchings by removing matched vertices
        def greedy_matching(candidates: list[int]) -> list[tuple[int, int]]:
            if len(candidates) < 2:
                return []
            edges: list[tuple[float, int, int]] = []
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    p, q = candidates[i], candidates[j]
                    w = 1.0 / (1.0 + abs(p - q))
                    edges.append((w, p, q))
            edges.sort(key=lambda x: (-x[0], x[1], x[2]))
            used: set[int] = set()
            match: list[tuple[int, int]] = []
            for w, p, q in edges:
                if p not in used and q not in used:
                    match.append((p, q))
                    used.add(p)
                    used.add(q)
            return match

        # produce up to 3 alternating matchings (enough for auto L logic)
        P_star_seq: list[list[tuple[int, int]]] = []
        remaining = list(C)
        for _ in range(3):
            M_l = greedy_matching(remaining)
            P_star_seq.append(M_l)
            # remove matched vertices for the next layer
            rem_set = set()
            for (p, q) in M_l:
                rem_set.add(p)
                rem_set.add(q)
            remaining = [x for x in remaining if x not in rem_set]
            if len(M_l) == 0:
                # keep appending empties to have length 3
                remaining = []

        # Strong-correlation gating proxy: R_g>2 or Δ_HL≈0.20 Eh
        delta_HL_proxy = 0.20
        gate_strong = (self.R_g > 2) or (delta_HL_proxy <= 0.25)
        s_ann = 0.5 * max(0.0, (0.25 - delta_HL_proxy) / 0.25) + 0.5 * max(0.0, (self.R_g - 2) / 2.0)
        self.s_ann = float(_np.clip(s_ann, 0.0, 1.0))

        # Auto layers
        any_hyb_nonempty = any(len(m) > 0 for m in P_star_seq)
        auto_L = 3 if (gate_strong and any_hyb_nonempty and self.n_spatial >= 6) else 2
        self.L = int(L) if L is not None else auto_L
        self.L = max(1, self.L)

        # Truncate/extend matching list to L (empties if needed)
        self.P_star_layers: list[list[tuple[int, int]]] = [P_star_seq[i] if i < len(P_star_seq) else [] for i in range(self.L)]
        self.hybrid_active_layers = [gate_strong and (len(self.P_star_layers[i]) > 0) for i in range(self.L)]

        # ---------------- Parameter bookkeeping ----------------
        # Layer-wise shapes
        self.layer_shapes = {
            "pair_s": [self.R_g for _ in range(self.L)],
            "pair_t": [self.R_g for _ in range(self.L)],
            "zz_gamma": [self.B_zz for _ in range(self.L)],
            "hyb": [3 if self.hybrid_active_layers[ell] else 0 for ell in range(self.L)],
            "xyA_beta": [self.R_xy for _ in range(self.L)],
            "xyB_beta": [self.M_xyB for _ in range(self.L)],
        }

        # Build flat parameter index slices per layer
        self._slices = {k: [] for k in self.layer_shapes}
        idx = 0
        for ell in range(self.L):
            for key in ["pair_s", "pair_t", "zz_gamma", "hyb", "xyA_beta", "xyB_beta"]:
                width = int(self.layer_shapes[key][ell])
                self._slices[key].append(slice(idx, idx + width))
                idx += width
        self.n_params = int(idx)

    # ----- helpers -----
    def _alpha(self, p: int) -> int:
        return self.alpha_offset + p

    def _beta(self, p: int) -> int:
        return self.beta_offset + p

    def _xy_same_spin(self, theta: float, p: int, q: int) -> None:
        if p == q:
            return
        # exp(i theta (XX+YY)/2)  -> IsingXY with phi=2*theta
        qml.IsingXY(phi=2.0 * theta, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingXY(phi=2.0 * theta, wires=[self._beta(p), self._beta(q)])

    def _zz(self, chi: float, u: int, v: int) -> None:
        if u == v:
            return
        # exp(i chi ZZ/4) -> IsingZZ with phi = -chi/2
        qml.IsingZZ(phi=-0.5 * chi, wires=[u, v])

    # ----- circuit -----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """AGP‑AMH‑PF ansatz circuit.

        Args:
            params: Flat vector of trainable parameters (shape (n_params,)).
        """
        # HF reference state (Jordan–Wigner ordering): fill first n_electrons spin orbitals
        for w in range(min(self.n_electrons, self.n_spin)):
            qml.PauliX(wires=w)

        u_modes = self.u_modes  # (R_g, n_spatial)
        W_xyA = self.W_xyA      # (R_xy, n_spatial, n_spatial)
        ZZ_feat = self.ZZ_features  # (B_zz, n_spin, n_spin)
        XYB_feat = self.XYB_features  # (M_xyB, n_spatial, n_spatial)

        for ell in range(self.L):
            s_slice = self._slices["pair_s"][ell]
            t_slice = self._slices["pair_t"][ell]
            zz_slice = self._slices["zz_gamma"][ell]
            hyb_slice = self._slices["hyb"][ell]
            xya_slice = self._slices["xyA_beta"][ell]
            xyb_slice = self._slices["xyB_beta"][ell]

            s_vec = params[s_slice]
            t_vec = params[t_slice]
            gamma_vec = params[zz_slice]
            betaA_vec = params[xya_slice]
            betaB_vec = params[xyb_slice]

            # U_pair: AGP XY and singlet ZZ on spatial pairs p<q
            if self.n_spatial > 1:
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        prod = u_modes[:, p] * u_modes[:, q] if u_modes.size > 0 else qnp.array([])
                        kappa_pq = qnp.dot(s_vec, prod) if s_vec.size > 0 else 0.0
                        lambda_pq = qnp.dot(t_vec, prod) if t_vec.size > 0 else 0.0
                        if kappa_pq != 0.0:
                            self._xy_same_spin(theta=kappa_pq, p=p, q=q)
                        if lambda_pq != 0.0:
                            pa, pb = self._alpha(p), self._beta(p)
                            qa, qb = self._alpha(q), self._beta(q)
                            self._zz(chi=lambda_pq, u=pa, v=pb)
                            self._zz(chi=lambda_pq, u=qa, v=qb)
                            self._zz(chi=-lambda_pq, u=pa, v=qb)
                            self._zz(chi=-lambda_pq, u=pb, v=qa)

            # U_ZZ: distance-binned, spin-tied Jastrow
            if self.B_zz > 0 and self.n_spin > 1:
                for u in range(self.n_spin):
                    for v in range(u + 1, self.n_spin):
                        phi_uv = qnp.dot(gamma_vec, ZZ_feat[:, u, v]) if gamma_vec.size > 0 else 0.0
                        if phi_uv != 0.0:
                            self._zz(chi=phi_uv, u=u, v=v)

            # U_hyb^(ℓ): alternating matching (per-layer)
            if hyb_slice.stop - hyb_slice.start == 3 and self.hybrid_active_layers[ell]:
                xi, a, b = params[hyb_slice][0], params[hyb_slice][1], params[hyb_slice][2]
                xi_s, a_s, b_s = xi * self.s_ann, a * self.s_ann, b * self.s_ann
                for (p, q) in self.P_star_layers[ell]:
                    if xi_s != 0.0:
                        self._xy_same_spin(theta=xi_s, p=p, q=q)
                    if a_s != 0.0:
                        pa, pb = self._alpha(p), self._beta(p)
                        qa, qb = self._alpha(q), self._beta(q)
                        self._zz(chi=a_s, u=pa, v=qa)
                        self._zz(chi=a_s, u=pa, v=qb)
                        self._zz(chi=a_s, u=pb, v=qa)
                        self._zz(chi=a_s, u=pb, v=qb)
                    if b_s != 0.0:
                        self._xy_same_spin(theta=b_s, p=p, q=q)
                    if a_s != 0.0:
                        pa, pb = self._alpha(p), self._beta(p)
                        qa, qb = self._alpha(q), self._beta(q)
                        self._zz(chi=-a_s, u=pa, v=qa)
                        self._zz(chi=-a_s, u=pa, v=qb)
                        self._zz(chi=-a_s, u=pb, v=qa)
                        self._zz(chi=-a_s, u=pb, v=qb)

            # U_XY_A: spectral XY (same-spin)
            if self.R_xy > 0 and self.n_spatial > 1:
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        theta_A = qnp.tensordot(betaA_vec, W_xyA[:, p, q], axes=1) if betaA_vec.size > 0 else 0.0
                        if theta_A != 0.0:
                            self._xy_same_spin(theta=theta_A, p=p, q=q)

            # U_XY_B: feature-binned XY (same-spin)
            if self.M_xyB > 0 and self.n_spatial > 1:
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        theta_B = qnp.tensordot(betaB_vec, XYB_feat[:, p, q], axes=1) if betaB_vec.size > 0 else 0.0
                        if theta_B != 0.0:
                            self._xy_same_spin(theta=theta_B, p=p, q=q)
