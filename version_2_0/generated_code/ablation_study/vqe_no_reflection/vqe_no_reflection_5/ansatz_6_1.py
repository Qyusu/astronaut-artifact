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

# Silence NumPy 2.0 deprecation warnings originating from external libraries
_warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar.*",
    category=DeprecationWarning,
)
_warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar.*",
    category=FutureWarning,
)


class AGPSHPFAnsatz(BaseVQEAnsatz):
    """Restored AGP Core + Selective Hybrid with Parameter Floors (AGP‑SH‑PF).

    A number-of-qubits–independent ansatz implementing the macro-layer stack:
        U_XY_B · U_XY_A · U_hyb (optional) · U_ZZ · U_pair

    Defaults automatically adapt to the Hamiltonian size and target active space.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian interface (restricted methods only)
        L (int | None): Macro-layer count; default auto: 2, or 3 if hybrid is active and N_spatial >= 6
        rank_geminal (int | None): Low-rank R_g for AGP modes; auto via >=95% spectral energy with floors
        rank_xy_spectral (int | None): Rank R for XY_A spectral modes; auto via >=95% spectral energy with floors
        bins_zz (int | None): Feature bin count B for ZZ-Jastrow; default B = max(4, min(5, ceil(sqrt(N_spatial))))
        bins_xyB (int | None): Feature bin count M for XY_B; default M = min(6, ceil(log2(N_spatial)))
        window_fraction (float | None): Fraction of spatial orbitals around Fermi to consider for hybrid; default 0.25
        seed (int | None): RNG seed for deterministic tie-breaking; default 7
        use_active_space (bool): If True, prefer active-space sizes; defaults to True

    Notes:
        - Only allowed MolecularHamiltonian methods are used.
        - HF reference is prepared by flipping the first N_e spin-orbital wires (Jordan–Wigner convention).
        - Parameters (``params``) are externally provided by the optimizer; only indexed access is used.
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
        window_fraction: float | None = None,
        seed: int | None = 7,
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes (restricted to allowed methods)
        n_qubits_min = self.hamiltonian.get_n_qubits()
        n_spin_total = (
            self.hamiltonian.get_active_spin_orbitals()
            if use_active_space and self.hamiltonian.get_active_spin_orbitals() > 0
            else self.hamiltonian.get_spin_orbitals()
        )
        n_electrons_total = (
            self.hamiltonian.get_active_electrons()
            if use_active_space and self.hamiltonian.get_active_electrons() > 0
            else self.hamiltonian.get_electrons()
        )

        # robust fallbacks
        if n_spin_total <= 0:
            n_spin_total = max(n_qubits_min, 2)  # at least 2 spin orbitals
        self.n_qubits = n_spin_total
        self.n_spin = n_spin_total
        self.n_spatial = max(self.n_spin // 2, 1)

        # spin partition (alpha first, beta second)
        self.alpha_offset = 0
        self.beta_offset = self.n_spatial

        # electrons (closed-shell assumption for init only)
        self.n_electrons = max(int(n_electrons_total), 0)
        self.n_occ_spatial = max(self.n_electrons // 2, 0)

        # RNG
        self._rng = _np.random.default_rng(seed if seed is not None else 7)

        # -------- Proxy matrices for automatic mode/feature construction --------
        # Pair-correlation proxy M_pair over spatial orbitals
        # Symmetric, decays with |p-q|
        M_pair = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    M_pair[p, q] = 0.0
                else:
                    d = abs(p - q)
                    M_pair[p, q] = 1.0 / (1.0 + d)  # simple monotone proxy

        # Fock-like proxy |F|
        F_abs = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for i in range(self.n_spatial):
            for j in range(self.n_spatial):
                if i == j:
                    F_abs[i, j] = 0.0
                else:
                    d = abs(i - j)
                    F_abs[i, j] = 1.0 / (1.2 + d) ** 1.5

        # Geminal modes u_k via eigen-decomposition of M_pair
        if self.n_spatial > 1:
            evals_g, evecs_g = _np.linalg.eigh((M_pair + M_pair.T) * 0.5)
            order_g = _np.argsort(evals_g)[::-1]
            evals_g = evals_g[order_g]
            evecs_g = evecs_g[:, order_g]
        else:
            evals_g = _np.array([0.0])
            evecs_g = _np.ones((self.n_spatial, 1))

        trace_g = _np.maximum(_np.sum(_np.clip(evals_g, 0.0, None)), 1e-12)
        cum_g = _np.cumsum(_np.clip(evals_g, 0.0, None)) / trace_g
        auto_Rg = 1
        for k in range(len(cum_g)):
            if cum_g[k] >= 0.95:
                auto_Rg = k + 1
                break
        auto_Rg = int(_np.clip(auto_Rg, 2, 4)) if self.n_spatial >= 2 else 1
        if self.n_spatial >= 8:
            auto_Rg = max(auto_Rg, 3)
        self.R_g = int(rank_geminal) if rank_geminal is not None else auto_Rg
        self.R_g = max(1, min(self.R_g, max(1, self.n_spatial)))

        # Store geminal modes (truncate to R_g)
        self.u_modes = qnp.array(evecs_g[:, : self.R_g].T)  # shape (R_g, n_spatial)

        # XY_A spectral modes from F_abs (symmetric)
        if self.n_spatial > 1:
            evals_f, evecs_f = _np.linalg.eigh((F_abs + F_abs.T) * 0.5)
            order_f = _np.argsort(evals_f)[::-1]
            evals_f = evals_f[order_f]
            evecs_f = evecs_f[:, order_f]
            s1 = float(evals_f[0]) if evals_f.size > 0 else 1.0
        else:
            evals_f = _np.array([0.0])
            evecs_f = _np.ones((self.n_spatial, 1))
            s1 = 1.0

        energy_total = _np.maximum(_np.sum(_np.clip(evals_f, 0.0, None)), 1e-12)
        cum_f = _np.cumsum(_np.clip(evals_f, 0.0, None)) / energy_total
        auto_R = 1
        for k in range(len(cum_f)):
            if cum_f[k] >= 0.95:
                auto_R = k + 1
                break
        spectrum_flat = False
        if evals_f.size >= 3 and s1 > 1e-12:
            sR = float(evals_f[min(auto_R - 1, evals_f.size - 1)])
            spectrum_flat = (sR / s1) > 0.6
        if self.n_spatial >= 8 and spectrum_flat:
            auto_R = max(auto_R, 3)
        self.R_xy = int(rank_xy_spectral) if rank_xy_spectral is not None else int(auto_R)
        self.R_xy = max(1, min(self.R_xy, max(1, self.n_spatial)))

        # Precompute symmetric pair bases W_k(u,v) = v_k(u) v_k(v), for spatial pairs
        W_list = []
        for k in range(self.R_xy):
            vk = evecs_f[:, k]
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

        # XY_B feature bins M
        default_M = int(_np.ceil(_np.log2(max(self.n_spatial, 2))))
        default_M = int(_np.clip(default_M, 1, 6))
        self.M_xyB = int(bins_xyB) if bins_xyB is not None else max(1, default_M)

        # Distance-based Gaussian features for ZZ and XY_B
        # centers spread across 1..(n_spatial-1)
        dmax = max(self.n_spatial - 1, 1)
        centers_zz = _np.linspace(1.0, float(dmax), num=self.B_zz)
        centers_xyB = _np.linspace(1.0, float(dmax), num=self.M_xyB)
        sigma_zz = max(self.n_spatial / 6.0, 1.0)
        sigma_xyB = max(self.n_spatial / 6.0, 1.0)

        # Precompute ZZ feature matrices over spin-orbital pairs (u,v)
        zz_feats = _np.zeros((self.B_zz, self.n_spin, self.n_spin), dtype=float)
        for u in range(self.n_spin):
            pu = u % self.n_spatial
            for v in range(self.n_spin):
                if v == u:
                    continue
                pv = v % self.n_spatial
                d = abs(pu - pv)
                for b, c in enumerate(centers_zz):
                    zz_feats[b, u, v] = _np.exp(-0.5 * ((d - c) / sigma_zz) ** 2)
        # zero diagonals and ensure symmetry by averaging
        for b in range(self.B_zz):
            mat = zz_feats[b]
            zz_feats[b] = (mat + mat.T) * 0.5
            _np.fill_diagonal(zz_feats[b], 0.0)
        self.ZZ_features = qnp.array(zz_feats)

        # Precompute XY_B feature matrices over spatial pairs only
        xyb_feats = _np.zeros((self.M_xyB, self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    continue
                d = abs(p - q)
                for m, c in enumerate(centers_xyB):
                    xyb_feats[m, p, q] = _np.exp(-0.5 * ((d - c) / sigma_xyB) ** 2)
        for m in range(self.M_xyB):
            mat = xyb_feats[m]
            xyb_feats[m] = (mat + mat.T) * 0.5
            _np.fill_diagonal(xyb_feats[m], 0.0)
        self.XYB_features = qnp.array(xyb_feats)

        # Hybrid selection P* around Fermi index (window by fraction of N)
        frac = 0.25 if window_fraction is None else float(window_fraction)
        frac = float(_np.clip(frac, 0.05, 0.5))
        window = max(2, int(_np.ceil(self.n_spatial * frac)))
        homo = max(self.n_occ_spatial - 1, 0)
        lumo = min(self.n_occ_spatial, self.n_spatial - 1)
        lo = max(0, min(homo, lumo) - window // 2)
        hi = min(self.n_spatial - 1, max(homo, lumo) + window // 2)
        C = list(range(lo, hi + 1))

        # Greedy maximum-weight matching using weight 1/(1+|p-q|)
        edges = []
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                p, q = C[i], C[j]
                w = 1.0 / (1.0 + abs(p - q))
                edges.append((w, p, q))
        edges.sort(key=lambda x: (-x[0], x[1], x[2]))
        used = set()
        P_star = []
        for w, p, q in edges:
            if p not in used and q not in used:
                P_star.append((p, q))
                used.add(p)
                used.add(q)
        self.P_star = P_star

        # Strong-correlation gating decision (no orbital energies available): use R_g>2
        self.hybrid_active = len(self.P_star) > 0 and (self.R_g > 2)

        # Annealing factor s_ann (proxy): with unknown gap, use Δ_HL≈0.20 Eh
        delta_HL_proxy = 0.20
        s1 = 0.5 * max(0.0, (0.25 - delta_HL_proxy) / 0.25)
        s2 = 0.5 * max(0.0, (self.R_g - 2) / 2.0)
        self.s_ann = float(_np.clip(s1 + s2, 0.0, 1.0))

        # Macro-layer count L
        auto_L = 3 if (self.hybrid_active and self.n_spatial >= 6) else 2
        self.L = int(L) if L is not None else auto_L
        self.L = max(1, self.L)

        # ---------------- Parameter bookkeeping ----------------
        self._layer_shapes = {
            "pair_s": self.R_g,
            "pair_t": self.R_g,
            "zz_gamma": self.B_zz,
            "hyb": 3 if self.hybrid_active else 0,
            "xyA_beta": self.R_xy,
            "xyB_beta": self.M_xyB,
        }

        self._slices = {
            "pair_s": [],
            "pair_t": [],
            "zz_gamma": [],
            "hyb": [],
            "xyA_beta": [],
            "xyB_beta": [],
        }

        idx = 0
        for _ in range(self.L):
            # pair s
            if self._layer_shapes["pair_s"] > 0:
                self._slices["pair_s"].append(slice(idx, idx + self._layer_shapes["pair_s"]))
                idx += self._layer_shapes["pair_s"]
            else:
                self._slices["pair_s"].append(slice(idx, idx))
            # pair t
            if self._layer_shapes["pair_t"] > 0:
                self._slices["pair_t"].append(slice(idx, idx + self._layer_shapes["pair_t"]))
                idx += self._layer_shapes["pair_t"]
            else:
                self._slices["pair_t"].append(slice(idx, idx))
            # zz
            if self._layer_shapes["zz_gamma"] > 0:
                self._slices["zz_gamma"].append(slice(idx, idx + self._layer_shapes["zz_gamma"]))
                idx += self._layer_shapes["zz_gamma"]
            else:
                self._slices["zz_gamma"].append(slice(idx, idx))
            # hyb
            if self._layer_shapes["hyb"] > 0:
                self._slices["hyb"].append(slice(idx, idx + self._layer_shapes["hyb"]))
                idx += self._layer_shapes["hyb"]
            else:
                self._slices["hyb"].append(slice(idx, idx))
            # xyA
            if self._layer_shapes["xyA_beta"] > 0:
                self._slices["xyA_beta"].append(slice(idx, idx + self._layer_shapes["xyA_beta"]))
                idx += self._layer_shapes["xyA_beta"]
            else:
                self._slices["xyA_beta"].append(slice(idx, idx))
            # xyB
            if self._layer_shapes["xyB_beta"] > 0:
                self._slices["xyB_beta"].append(slice(idx, idx + self._layer_shapes["xyB_beta"]))
                idx += self._layer_shapes["xyB_beta"]
            else:
                self._slices["xyB_beta"].append(slice(idx, idx))

        self.n_params = int(idx)

    def _alpha(self, p: int) -> int:
        return self.alpha_offset + p

    def _beta(self, p: int) -> int:
        return self.beta_offset + p

    def _apply_xy_same_spin(self, theta: float, p: int, q: int) -> None:
        # XY generator: exp(i theta (XX+YY)/2) => IsingXY(phi=2*theta)
        if p == q:
            return
        qml.IsingXY(phi=2.0 * theta, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingXY(phi=2.0 * theta, wires=[self._beta(p), self._beta(q)])

    def _apply_zz(self, chi: float, u: int, v: int) -> None:
        # Want exp(i chi ZZ/4) => IsingZZ(phi=-chi/2)
        if u == v:
            return
        qml.IsingZZ(phi=-0.5 * chi, wires=[u, v])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the AGP-SH-PF ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        # 1) Prepare HF reference |HF> via Jordan–Wigner (flip first Ne qubits)
        for w in range(min(self.n_electrons, self.n_spin)):
            qml.PauliX(wires=w)

        # Static bases (constants)
        u_modes = self.u_modes  # (R_g, n_spatial)
        W_xyA = self.W_xyA      # (R_xy, n_spatial, n_spatial)
        ZZ_feat = self.ZZ_features  # (B_zz, n_spin, n_spin)
        XYB_feat = self.XYB_features  # (M_xyB, n_spatial, n_spatial)

        # Iterate macro-layers
        for ell in range(self.L):
            # Slice this layer's parameters
            s_slice = self._slices["pair_s"][ell]
            t_slice = self._slices["pair_t"][ell]
            zz_slice = self._slices["zz_gamma"][ell]
            hyb_slice = self._slices["hyb"][ell]
            xya_slice = self._slices["xyA_beta"][ell]
            xyb_slice = self._slices["xyB_beta"][ell]

            s_vec = params[s_slice] if s_slice.stop > s_slice.start else qnp.array([])
            t_vec = params[t_slice] if t_slice.stop > t_slice.start else qnp.array([])
            gamma_vec = params[zz_slice] if zz_slice.stop > zz_slice.start else qnp.array([])
            hyb_vec = params[hyb_slice] if hyb_slice.stop > hyb_slice.start else qnp.array([])
            betaA_vec = params[xya_slice] if xya_slice.stop > xya_slice.start else qnp.array([])
            betaB_vec = params[xyb_slice] if xyb_slice.stop > xyb_slice.start else qnp.array([])

            # U_pair: geminal XY + singlet-correlating ZZ on spatial pairs p<q
            if self.n_spatial > 1 and self.R_g > 0:
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        if self.R_g > 0:
                            # kappa_{pq} and lambda_{pq}
                            up = u_modes[:, p]
                            uq = u_modes[:, q]
                            prod = up * uq  # (R_g,)
                            kappa_pq = qnp.dot(s_vec, prod) if s_vec.size > 0 else 0.0
                            lam_pq = qnp.dot(t_vec, prod) if t_vec.size > 0 else 0.0
                        else:
                            kappa_pq = 0.0
                            lam_pq = 0.0

                        # Same-spin XY mix on (pα,qα) and (pβ,qβ)
                        if kappa_pq != 0.0:
                            self._apply_xy_same_spin(theta=kappa_pq, p=p, q=q)

                        # Singlet-correlating ZZ combination
                        if lam_pq != 0.0:
                            pa, pb = self._alpha(p), self._beta(p)
                            qa, qb = self._alpha(q), self._beta(q)
                            # + ZpαZpβ
                            self._apply_zz(chi=lam_pq, u=pa, v=pb)
                            # + ZqαZqβ
                            self._apply_zz(chi=lam_pq, u=qa, v=qb)
                            # - ZpαZqβ
                            self._apply_zz(chi=-lam_pq, u=pa, v=qb)
                            # - ZpβZqα
                            self._apply_zz(chi=-lam_pq, u=pb, v=qa)

            # U_ZZ: irrep-aware Jastrow (here distance-binned, spin-tied)
            if self.B_zz > 0 and self.n_spin > 1:
                for u in range(self.n_spin):
                    for v in range(u + 1, self.n_spin):
                        # phi(u,v) = sum_b gamma_b * Phi_b(u,v)
                        if gamma_vec.size > 0:
                            phi_uv = qnp.dot(gamma_vec, ZZ_feat[:, u, v])
                        else:
                            phi_uv = 0.0
                        if phi_uv != 0.0:
                            self._apply_zz(chi=phi_uv, u=u, v=v)

            # U_hyb: selective hybrid micro-layer (gated)
            if self.hybrid_active and hyb_vec.size == 3 and len(self.P_star) > 0:
                xi, a, b = hyb_vec[0], hyb_vec[1], hyb_vec[2]
                scale = self.s_ann
                xi_s, a_s, b_s = xi * scale, a * scale, b * scale
                for (p, q) in self.P_star:
                    # First factor: conditional XY approximated as scaled XY
                    if xi_s != 0.0:
                        self._apply_xy_same_spin(theta=xi_s, p=p, q=q)
                    # Sandwich e^{i a A*} e^{i b B*} e^{-i a A*}
                    if a_s != 0.0:
                        # A* = sum over spin ZZ/4 across (p,q)
                        pa, pb = self._alpha(p), self._beta(p)
                        qa, qb = self._alpha(q), self._beta(q)
                        self._apply_zz(chi=a_s, u=pa, v=qa)
                        self._apply_zz(chi=a_s, u=pa, v=qb)
                        self._apply_zz(chi=a_s, u=pb, v=qa)
                        self._apply_zz(chi=a_s, u=pb, v=qb)
                    if b_s != 0.0:
                        # B* = sum same-spin XY
                        self._apply_xy_same_spin(theta=b_s, p=p, q=q)
                    if a_s != 0.0:
                        # inverse
                        pa, pb = self._alpha(p), self._beta(p)
                        qa, qb = self._alpha(q), self._beta(q)
                        self._apply_zz(chi=-a_s, u=pa, v=qa)
                        self._apply_zz(chi=-a_s, u=pa, v=qb)
                        self._apply_zz(chi=-a_s, u=pb, v=qa)
                        self._apply_zz(chi=-a_s, u=pb, v=qb)

            # U_XY_A: spectral XY pass (same-spin only)
            if self.R_xy > 0 and self.n_spatial > 1:
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        if betaA_vec.size > 0:
                            theta_A = qnp.tensordot(betaA_vec, W_xyA[:, p, q], axes=1)
                        else:
                            theta_A = 0.0
                        if theta_A != 0.0:
                            self._apply_xy_same_spin(theta=theta_A, p=p, q=q)

            # U_XY_B: feature-binned XY (same-spin only)
            if self.M_xyB > 0 and self.n_spatial > 1:
                for p in range(self.n_spatial):
                    for q in range(p + 1, self.n_spatial):
                        if betaB_vec.size > 0:
                            theta_B = qnp.tensordot(betaB_vec, XYB_feat[:, p, q], axes=1)
                        else:
                            theta_B = 0.0
                        if theta_B != 0.0:
                            self._apply_xy_same_spin(theta=theta_B, p=p, q=q)
