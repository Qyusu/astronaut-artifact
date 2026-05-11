from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np
from math import ceil as _ceil, sqrt as _sqrt, log2 as _log2


class AGPHybMin(BaseVQEAnsatz):
    """Restored Pair-First AGP Backbone + Adaptive Minimal Hybrid (DAH+Comm) Micro-Layer (AGP-Hyb-Min).

    This ansatz constructs per-layer unitary as U_XY_B · U_XY_A · U_hyb · U_ZZ · U_pair, applied right-to-left.
    It auto-configures spectral modes and feature bases from simple, device-independent proxies and adapts
    parameter counts to the system size using only the allowed MolecularHamiltonian accessors.

    Hyperparameters are auto-set to robust defaults but can be overridden via __init__ arguments.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (restricted method access enforced)
        L (int | None, optional): number of macro-layers; default auto (2 or 3 if hybrid is enabled and system is not tiny)
        R_g (int | None, optional): rank for geminal factorization (2-4). Default auto via >=95% spectral coverage.
        R (int | None, optional): rank for XY_A spectral modes (2-4). Default auto via >=95% spectral coverage.
        B (int | None, optional): number of ZZ-Jastrow feature functions. Default B=min(5, ceil(sqrt(N_spatial))).
        M (int | None, optional): number of XY_B feature-bin parameters. Default M=min(6, ceil(log2(N_spatial))).
        enable_hybrid (bool | None, optional): enable DAH+Comm hybrid micro-layer. Default auto: on if R_g>2 else off.
        delta (float, optional): δ parameter (Eh) for hybrid weights. Default 0.1.
        tau (float, optional): τ parameter (Eh) for hybrid weights floor. Default 0.02.
        coverage (float, optional): spectral coverage threshold for auto ranks. Default 0.95.
        seed (int | None, optional): random seed placeholder (unused here, for API symmetry).

    Notes:
        - Only allowed MolecularHamiltonian getters are used.
        - The HF reference state is prepared by filling the first Ne electrons in spin-orbital order.
        - Spin wires mapping: for spatial orbital p, alpha wire=2*p, beta wire=2*p+1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        R_g: int | None = None,
        R: int | None = None,
        B: int | None = None,
        M: int | None = None,
        enable_hybrid: bool | None = None,
        delta: float = 0.1,
        tau: float = 0.02,
        coverage: float = 0.95,
        seed: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        if self.n_qubits != n_spin_orb:
            # fall back: ensure consistency with qubit count
            n_spin_orb = self.n_qubits
        self.n_spatial: int = max(1, n_spin_orb // 2)

        # Electrons: prefer active electrons if available
        n_active_e = int(self.hamiltonian.get_active_electrons())
        self.n_electrons: int = n_active_e if n_active_e > 0 else int(self.hamiltonian.get_electrons())
        self.n_electrons = max(0, min(self.n_electrons, self.n_qubits))

        # Convenience wire mapping
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Precompute spatial-pair list p<q
        self.pairs_spatial: list[tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.n_pairs_spatial: int = len(self.pairs_spatial)

        # Default feature proxies (device-independent)
        # M_pair proxy ~ |J-K|: here use smooth decaying with |p-q|
        self.M_pair = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    self.M_pair[p, q] = 0.0
                else:
                    self.M_pair[p, q] = 1.0 / (1.0 + abs(p - q))

        # F proxy for XY_A spectral modes: slightly longer range
        self.F_proxy = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    self.F_proxy[p, q] = 0.0
                else:
                    d = abs(p - q)
                    self.F_proxy[p, q] = 1.0 / (1.0 + 0.5 * (d ** 2))

        # Auto ranks via spectral coverage
        def _auto_rank(mat: _np.ndarray, min_r: int = 2, max_r: int = 4) -> int:
            if mat.size == 0:
                return min_r
            w, _ = _np.linalg.eigh((mat + mat.T) / 2.0)
            w = _np.abs(w)[::-1]
            tot = _np.sum(w) + 1e-12
            csum = 0.0
            r = 0
            for val in w:
                csum += val
                r += 1
                if csum / tot >= coverage or r >= max_r:
                    break
            r = max(min_r, min(max_r, r))
            return r

        auto_Rg = _auto_rank(self.M_pair)
        auto_R = _auto_rank(self.F_proxy)

        self.R_g: int = int(R_g) if R_g is not None else int(auto_Rg)
        self.R_g = max(2, min(4, self.R_g))
        self.R: int = int(R) if R is not None else int(auto_R)
        self.R = max(2, min(4, self.R))

        # B and M
        default_B = int(min(5, _ceil(_sqrt(self.n_spatial)))) if self.n_spatial > 1 else 1
        default_M = int(min(6, _ceil(_log2(self.n_spatial + 1)))) if self.n_spatial > 1 else 1
        self.B: int = int(B) if B is not None else default_B
        self.M: int = int(M) if M is not None else default_M
        self.B = max(1, self.B)
        self.M = max(1, self.M)

        # Hybrid enable heuristic
        self.enable_hybrid: bool = (
            bool(enable_hybrid) if enable_hybrid is not None else (self.R_g > 2)
        )
        self.delta: float = float(delta)
        self.tau: float = float(tau)

        # Layers
        if L is None:
            self.L: int = 3 if (self.enable_hybrid and self.n_spatial >= 6) else 2
        else:
            self.L = int(L)
            self.L = max(1, self.L)

        # Precompute geminal spectral modes u_k(p) and pair-mode products u_k(p)u_k(q)
        w_g, U_g = _np.linalg.eigh((self.M_pair + self.M_pair.T) / 2.0)
        # Order by descending |eigenvalue|
        idx_ord = _np.argsort(_np.abs(w_g))[::-1]
        U_g = U_g[:, idx_ord[: self.R_g]]  # shape: [N_spatial, R_g]
        self.u_modes = U_g.T.copy()  # shape: [R_g, N_spatial]
        # Precompute products per pair
        self.gem_pair_prods = _np.zeros((self.R_g, self.n_pairs_spatial), dtype=float)
        for k in range(self.R_g):
            for idx, (p, q) in enumerate(self.pairs_spatial):
                self.gem_pair_prods[k, idx] = float(self.u_modes[k, p] * self.u_modes[k, q])

        # XY_A spectral modes from F proxy
        w_a, U_a = _np.linalg.eigh((self.F_proxy + self.F_proxy.T) / 2.0)
        idx_ord_a = _np.argsort(_np.abs(w_a))[::-1]
        U_a = U_a[:, idx_ord_a[: self.R]]
        self.xyA_modes = U_a.T.copy()  # [R, N_spatial]
        self.xyA_pair_weights = _np.zeros((self.R, self.n_pairs_spatial), dtype=float)
        for k in range(self.R):
            for idx, (p, q) in enumerate(self.pairs_spatial):
                # Symmetrized mode product as a simple two-body weight
                self.xyA_pair_weights[k, idx] = float(self.xyA_modes[k, p] * self.xyA_modes[k, q])

        # ZZ feature bases Phi_b(dist, dE). We approximate dist=|p-q|, dE~|p-mid|+|q-mid|-const (index proxy)
        mid = 0.5 * (self.n_spatial - 1)
        max_d = max(1, self.n_spatial - 1)
        # Centers for Gaussians over distance
        centers = _np.linspace(0.0, float(max_d), num=self.B)
        width = 0.5 + 0.2 * max_d
        self.zz_features = _np.zeros((self.B, self.n_pairs_spatial), dtype=float)
        for b in range(self.B):
            c = centers[b]
            for idx, (p, q) in enumerate(self.pairs_spatial):
                dist = abs(p - q)
                dE = abs(p - mid) + abs(q - mid)
                # Feature: product of a radial Gaussian in dist and a soft energy window
                phi = _np.exp(-((dist - c) ** 2) / (2.0 * (width ** 2))) * (1.0 / (1.0 + 0.2 * dE))
                self.zz_features[b, idx] = float(phi)

        # XY_B feature bins Psi_m based on distance buckets
        # Define M bins over distance range [1..max_d]
        bin_edges = _np.linspace(1.0, float(max_d), num=self.M + 1) if max_d >= 1 else _np.array([0.0, 1.0])
        self.xyB_features = _np.zeros((self.M, self.n_pairs_spatial), dtype=float)
        for m in range(self.M):
            lo = bin_edges[m]
            hi = bin_edges[m + 1]
            for idx, (p, q) in enumerate(self.pairs_spatial):
                dist = float(abs(p - q))
                self.xyB_features[m, idx] = 1.0 if (dist >= lo and dist < hi) else 0.0
            # Smooth to avoid hard discontinuities
            if _np.sum(self.xyB_features[m]) == 0 and self.n_pairs_spatial > 0:
                # fallback: small uniform weight
                self.xyB_features[m, :] = 1.0 / float(self.n_pairs_spatial)

        # Hybrid matching P*: greedy maximum-weight matching per spatial block (single block here)
        # Energy proxy eps_p ~ (p-mid)
        eps = _np.array([p - mid for p in range(self.n_spatial)], dtype=float)
        w_p = _np.zeros(self.n_spatial, dtype=float)
        for p in range(self.n_spatial):
            w_p[p] = 1.0 / max(self.delta + abs(eps[p]), self.tau)
        # Pair weights
        weights = []
        for p, q in self.pairs_spatial:
            S_pq = abs(self.M_pair[p, q]) * w_p[p] * w_p[q]
            weights.append((S_pq, p, q))
        weights.sort(reverse=True, key=lambda x: x[0])
        used = set()
        Pstar = []
        for _, p, q in weights:
            if p not in used and q not in used:
                used.add(p)
                used.add(q)
                Pstar.append((p, q))
        self.Pstar = Pstar  # list of matched spatial pairs

        # Parameter counts per layer
        self.per_layer_param_counts = {
            "s": self.R_g,
            "t": self.R_g,
            "gamma": self.B,  # single irrep block default
            "beta_A": self.R,
            "beta_B": self.M,
            "hyb": 3 if self.enable_hybrid else 0,  # xi, a, b
        }
        self.per_layer_total = (
            self.per_layer_param_counts["s"]
            + self.per_layer_param_counts["t"]
            + self.per_layer_param_counts["gamma"]
            + self.per_layer_param_counts["beta_A"]
            + self.per_layer_param_counts["beta_B"]
            + self.per_layer_param_counts["hyb"]
        )
        self.n_params = self.L * self.per_layer_total

        # Build index offsets for slicing params
        self._offsets_per_layer = {}
        offs = 0
        self._offsets_per_layer["s"] = (offs, offs + self.per_layer_param_counts["s"]) ; offs += self.per_layer_param_counts["s"]
        self._offsets_per_layer["t"] = (offs, offs + self.per_layer_param_counts["t"]) ; offs += self.per_layer_param_counts["t"]
        self._offsets_per_layer["gamma"] = (offs, offs + self.per_layer_param_counts["gamma"]) ; offs += self.per_layer_param_counts["gamma"]
        self._offsets_per_layer["beta_A"] = (offs, offs + self.per_layer_param_counts["beta_A"]) ; offs += self.per_layer_param_counts["beta_A"]
        self._offsets_per_layer["beta_B"] = (offs, offs + self.per_layer_param_counts["beta_B"]) ; offs += self.per_layer_param_counts["beta_B"]
        if self.enable_hybrid:
            self._offsets_per_layer["hyb"] = (offs, offs + 3) ; offs += 3
        else:
            self._offsets_per_layer["hyb"] = (offs, offs)

    # ---------- helper gate applications ----------
    def _apply_xy(self, theta: float, w1: int, w2: int) -> None:
        # Implements exp(i theta/2 (XX+YY)) via product of IsingXX, IsingYY
        qml.IsingXX(phi=-theta, wires=[w1, w2])
        qml.IsingYY(phi=-theta, wires=[w1, w2])

    def _apply_zz(self, phi: float, w1: int, w2: int) -> None:
        # Implements exp(i phi/4 ZZ)
        qml.PauliRot(theta=-(phi / 2.0), pauli_word="ZZ", wires=[w1, w2])

    def _prepare_hf(self) -> None:
        # Hartree-Fock as filling the first n_electrons spin-orbitals
        occ = _np.zeros(self.n_qubits, dtype=int)
        occ[: self.n_electrons] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the AGP-Hyb-Min ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Do not modify 'params' in-place.
        """
        # 1) Prepare HF reference state
        self._prepare_hf()

        # Early exit if no spatial pairs
        if self.n_pairs_spatial == 0:
            return

        # Iterate over macro-layers
        for layer in range(self.L):
            base = layer * self.per_layer_total
            # Slice parameter segments for this layer
            s_beg, s_end = self._offsets_per_layer["s"]
            t_beg, t_end = self._offsets_per_layer["t"]
            g_beg, g_end = self._offsets_per_layer["gamma"]
            a_beg, a_end = self._offsets_per_layer["beta_A"]
            b_beg, b_end = self._offsets_per_layer["beta_B"]
            h_beg, h_end = self._offsets_per_layer["hyb"]

            s_seg = params[base + s_beg : base + s_end]
            t_seg = params[base + t_beg : base + t_end]
            gamma_seg = params[base + g_beg : base + g_end]
            betaA_seg = params[base + a_beg : base + a_end]
            betaB_seg = params[base + b_beg : base + b_end]
            if h_end > h_beg:
                xi = params[base + h_beg + 0]
                a_comm = params[base + h_beg + 1]
                b_comm = params[base + h_beg + 2]
            else:
                xi = 0.0
                a_comm = 0.0
                b_comm = 0.0

            # ---------------------------------
            # U_pair: pair-first AGP singlet-pair block
            # ---------------------------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                # kappa_{pq} = sum_k s_k u_k(p)u_k(q); lambda_{pq} = sum_k t_k u_k(p)u_k(q)
                kappa = 0.0
                lam = 0.0
                for k in range(self.R_g):
                    prod = self.gem_pair_prods[k, idx]
                    kappa = kappa + s_seg[k] * prod
                    lam = lam + t_seg[k] * prod
                # Same-spin XY exchanges
                self._apply_xy(theta=kappa, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_xy(theta=kappa, w1=self._beta(p), w2=self._beta(q))
                # Local ZZ Jastrow-like within pair (commuting terms)
                # +lambda: (pα,pβ), (qα,qβ); -lambda: (pα,qβ), (pβ,qα)
                self._apply_zz(phi=lam, w1=self._alpha(p), w2=self._beta(p))
                self._apply_zz(phi=lam, w1=self._alpha(q), w2=self._beta(q))
                self._apply_zz(phi=-lam, w1=self._alpha(p), w2=self._beta(q))
                self._apply_zz(phi=-lam, w1=self._beta(p), w2=self._alpha(q))

            # ---------------------------------
            # U_ZZ: Irrep-aware ZZ-Jastrow (single block proxy)
            # ---------------------------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                phi_pq = 0.0
                for b in range(self.B):
                    phi_pq = phi_pq + gamma_seg[b] * self.zz_features[b, idx]
                # Apply across αα, ββ, αβ, βα (spin-tied)
                self._apply_zz(phi=phi_pq, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_zz(phi=phi_pq, w1=self._beta(p), w2=self._beta(q))
                self._apply_zz(phi=phi_pq, w1=self._alpha(p), w2=self._beta(q))
                self._apply_zz(phi=phi_pq, w1=self._beta(p), w2=self._alpha(q))

            # ---------------------------------
            # U_hyb: minimal hybrid micro-layer (DAH approx) + commutator sandwich
            # ---------------------------------
            if self.enable_hybrid and len(self.Pstar) > 0:
                # DAH factor (approximated by XY with scalar xi per spin; preserves N, Sz)
                for (p, q) in self.Pstar:
                    self._apply_xy(theta=xi, w1=self._alpha(p), w2=self._alpha(q))
                    self._apply_xy(theta=xi, w1=self._beta(p), w2=self._beta(q))
                # Commutator sandwich U_comm = exp(i a A*) exp(i b B*) exp(-i a A*)
                # A*: sum over (p,q) in P* of ((Zpα+Zpβ)(Zqα+Zqβ))/4 => 4 ZZ terms each with 1/4
                if abs(a_comm) > 0:
                    for (p, q) in self.Pstar:
                        self._apply_zz(phi=a_comm, w1=self._alpha(p), w2=self._alpha(q))
                        self._apply_zz(phi=a_comm, w1=self._alpha(p), w2=self._beta(q))
                        self._apply_zz(phi=a_comm, w1=self._beta(p), w2=self._alpha(q))
                        self._apply_zz(phi=a_comm, w1=self._beta(p), w2=self._beta(q))
                if abs(b_comm) > 0:
                    for (p, q) in self.Pstar:
                        self._apply_xy(theta=b_comm, w1=self._alpha(p), w2=self._alpha(q))
                        self._apply_xy(theta=b_comm, w1=self._beta(p), w2=self._beta(q))
                if abs(a_comm) > 0:
                    # Adjoint of exp(i a A*): use -a
                    for (p, q) in self.Pstar:
                        self._apply_zz(phi=-a_comm, w1=self._alpha(p), w2=self._alpha(q))
                        self._apply_zz(phi=-a_comm, w1=self._alpha(p), w2=self._beta(q))
                        self._apply_zz(phi=-a_comm, w1=self._beta(p), w2=self._alpha(q))
                        self._apply_zz(phi=-a_comm, w1=self._beta(p), w2=self._beta(q))

            # ---------------------------------
            # U_XY_A: compact Gaussian XY_A pass (spectral modes of |F| proxy)
            # ---------------------------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                theta_A = 0.0
                for k in range(self.R):
                    theta_A = theta_A + betaA_seg[k] * self.xyA_pair_weights[k, idx]
                self._apply_xy(theta=theta_A, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_xy(theta=theta_A, w1=self._beta(p), w2=self._beta(q))

            # ---------------------------------
            # U_XY_B: feature-binned Gaussian XY_B pass
            # ---------------------------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                theta_B = 0.0
                for m in range(self.M):
                    theta_B = theta_B + betaB_seg[m] * self.xyB_features[m, idx]
                self._apply_xy(theta=theta_B, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_xy(theta=theta_B, w1=self._beta(p), w2=self._beta(q))
