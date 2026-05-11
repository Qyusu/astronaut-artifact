from typing import Dict, List, Optional, Tuple, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class T2ECHO2DIBGJAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Echo Commutator, 2D Irrep-Bias in XY_A, and Global Low-Rank Jastrow (T2-ECHO-2DIB-GJ)

    A device- and qubit-count-independent chemistry-inspired ansatz implementing the macro-layer
    ordering per layer ℓ (applied right-to-left to |HF>):
        U^(ℓ) = U_XY_B^(ℓ) · U_XY_A,2D^(ℓ) · U_echo^(ℓ) · U_ZZ,glob^(ℓ) · U_pair^(ℓ)

    Hyperparameters default automatically from system size.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        echo_lambda_d: float = 1.0,
        echo_eta_w: float = 0.3,
        enable_echo: Optional[bool] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Determine spin-orbital and spatial-orbital counts
        try:
            n_spin = int(self.hamiltonian.get_active_spin_orbitals())
            if n_spin <= 0:
                n_spin = int(self.hamiltonian.get_spin_orbitals())
        except Exception:
            n_spin = int(self.hamiltonian.get_spin_orbitals())
        if n_spin <= 0:
            n_spin = self.n_qubits
        self.n_spin = n_spin
        self.n_spatial = max(1, self.n_spin // 2)

        # Macro-layer count (heuristic): L=3 for larger/stronger correlated systems; else L=2
        if L is None:
            self.L = 3 if self.n_spatial >= 10 else 2
        else:
            self.L = max(1, int(L))

        # Rank/feature counts (automatic defaults consistent with the design)
        # Geminal rank R_g
        self.R_g = 3 if self.n_spatial >= 10 else 2
        # Spectral XY_A rank R (floors and caps)
        if self.n_spatial >= 10:
            self.R = min(6, max(3, int(np.ceil(np.sqrt(self.n_spatial)))))
        else:
            self.R = min(4, max(2, int(np.ceil(np.sqrt(self.n_spatial) / 1.5))))
        # ZZ binned features B
        self.B = min(6, int(np.ceil(np.sqrt(self.n_spatial)) + 1))
        if self.n_spatial >= 8:
            self.B = max(self.B, 4)
        # XY_B features M
        self.M = min(6, max(2, int(np.ceil(np.log2(self.n_spatial + 1)))))

        # Echo gate enable
        if enable_echo is None:
            self.enable_echo = bool(self.R_g > 2 or self.n_spatial >= 12)
        else:
            self.enable_echo = bool(enable_echo)
        self.echo_lambda_d = float(echo_lambda_d)
        self.echo_eta_w = float(echo_eta_w)

        # Indexing helpers
        self.alpha = 0
        self.beta = 1

        # Precompute spatial and qubit pair structures
        self.spatial_pairs: List[Tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.all_qubit_pairs: List[Tuple[int, int]] = [
            (u, v) for u in range(self.n_spin) for v in range(u + 1, self.n_spin)
        ]

        # Distances on spatial graph (simple linear chain proxy)
        self.dist_sp = np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                self.dist_sp[p, q] = abs(p - q)
        # Pairwise medians and thresholds
        if len(self.spatial_pairs) > 0:
            dvals = np.array([self.dist_sp[p, q] for (p, q) in self.spatial_pairs])
            self.d_star = float(np.median(dvals))
        else:
            self.d_star = 1.0
        # Use dist as Δε proxy when orbital energies are unavailable
        self.delta_star = float(self.d_star)

        # DCT-like orthonormal basis functions u_k(p) over spatial orbitals for low-rank factorizations
        self.u_basis_geminal = self._build_dct_basis(self.R_g, self.n_spatial)
        # Top component u1 for global Jastrow augmentation
        self.u1_spatial = self.u_basis_geminal[0].copy()

        # Spectral XY basis (reuse DCT on spatial orb index)
        self.w_basis_xy = self._build_dct_basis(self.R, self.n_spatial)

        # Gaussian bin centers for ZZ and XY_B on distance feature
        self.zz_centers, self.zz_sigma = self._gaussian_centers_sigma(self.B, self.n_spatial)
        self.xyb_centers, self.xyb_sigma = self._gaussian_centers_sigma(self.M, self.n_spatial)

        # Echo perfect matching over spatial orbitals: nearest-neighbor greedy (irrep-agnostic fallback)
        self.P_comm: List[Tuple[int, int]] = []
        used = set()
        for p in range(0, self.n_spatial - 1, 2):
            self.P_comm.append((p, p + 1))
            used.add(p)
            used.add(p + 1)
        # A distance weight per matched pair
        self.echo_wd: Dict[Tuple[int, int], float] = {}
        for (p, q) in self.P_comm:
            d = abs(p - q)
            wd = float(np.exp(self.echo_lambda_d * (d - self.d_star)))
            self.echo_wd[(p, q)] = wd

        # Parameter bookkeeping per layer (flat vector params)
        self.layer_slices: List[Dict[str, slice]] = []
        idx = 0
        for _ in range(self.L):
            s_s = slice(idx, idx + self.R_g)
            idx += self.R_g
            t_s = slice(idx, idx + self.R_g)
            idx += self.R_g
            zz_s = slice(idx, idx + self.B)
            idx += self.B
            zzg_s = slice(idx, idx + 1)
            idx += 1
            if self.enable_echo:
                echo_s = slice(idx, idx + 2)
                idx += 2
            else:
                echo_s = slice(0, 0)  # empty
            xya_s = slice(idx, idx + self.R)
            idx += self.R
            xya_bias_s = slice(idx, idx + 4)
            idx += 4
            xyb_s = slice(idx, idx + self.M)
            idx += self.M
            self.layer_slices.append(
                {
                    "s": s_s,
                    "t": t_s,
                    "zz": zz_s,
                    "zz_glob": zzg_s,
                    "echo": echo_s,
                    "xya": xya_s,
                    "xya_bias": xya_bias_s,
                    "xyb": xyb_s,
                }
            )
        self.n_params = idx

    def _build_dct_basis(self, R: int, n: int) -> np.ndarray:
        # Orthonormal DCT-II basis (k = 1..R) over indices p = 0..n-1
        if n <= 0:
            return np.zeros((R, 0))
        basis = np.zeros((R, n), dtype=float)
        p = np.arange(n, dtype=float)
        for k in range(1, R + 1):
            vec = np.cos(np.pi * k * (p + 0.5) / float(n))
            vec = vec / np.linalg.norm(vec) if np.linalg.norm(vec) > 0 else vec
            basis[k - 1, :] = vec
        return basis

    def _gaussian_centers_sigma(self, K: int, n_spatial: int) -> Tuple[np.ndarray, float]:
        # Centers across distances in [1, n_spatial-1]; sigma scales with span
        if n_spatial <= 1:
            return np.zeros((K,), dtype=float), 1.0
        dmin, dmax = 1.0, float(max(1, n_spatial - 1))
        centers = np.linspace(dmin, dmax, num=K, dtype=float)
        sigma = max(1.0, (dmax - dmin) / max(3.0, float(K)))
        return centers, sigma

    def _u(self, p: int, spin: int) -> int:
        # Map spatial index and spin to qubit wire index assuming interleaved (alpha=0, beta=1)
        return 2 * p + (spin & 1)

    def _dist_sp(self, p: int, q: int) -> float:
        return float(abs(p - q))

    def _phi_bins(self, dist_val: float, centers: np.ndarray, sigma: float) -> np.ndarray:
        # Radial Gaussian features in distance
        if sigma <= 0:
            sigma = 1.0
        x = (dist_val - centers) / sigma
        return qml.numpy.exp(-0.5 * x * x)

    def _theta_xyA(self, p: int, q: int, beta_A: np.ndarray, zeta_bias: np.ndarray):
        # θ_A(u,v) = sum_k β_k W_k(p,q) + quadrant biases in 2D (dist, Δε) with thresholds
        # Use product form W_k(p,q) = w_k(p) * w_k(q)
        prod_spec = qml.numpy.dot(beta_A, self.w_basis_xy[:, p] * self.w_basis_xy[:, q])
        dist_val = self._dist_sp(p, q)
        delta_val = dist_val  # Δε proxy
        dlt = dist_val < self.d_star
        elt = abs(delta_val) < self.delta_star
        # Quadrants order: (<d*,<Δ*), (<d*,≥Δ*), (≥d*,<Δ*), (≥d*,≥Δ*)
        idx = (0 if dlt else 2) + (0 if elt else 1)
        return prod_spec + zeta_bias[idx]

    def _theta_xyB(self, dist_val: float, beta_B: np.ndarray):
        feats = self._phi_bins(dist_val=dist_val, centers=self.xyb_centers, sigma=self.xyb_sigma)
        return qml.numpy.dot(beta_B, feats)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-ECHO-2DIB-GJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # Prepare Hartree-Fock reference |HF>
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
            if n_e <= 0:
                n_e = int(self.hamiltonian.get_electrons())
        except Exception:
            n_e = int(self.hamiltonian.get_electrons())
        n_e = max(0, min(n_e, self.n_spin))
        for w in range(n_e):
            qml.PauliX(wires=w)

        # Precompute all-qubit-pair spatial indices
        qubit_to_spatial = [u // 2 for u in range(self.n_spin)]

        for layer in range(self.L):
            sl = self.layer_slices[layer]
            # Extract layer parameters
            s_vec = params[sl["s"]]  # shape (R_g,)
            t_vec = params[sl["t"]]  # shape (R_g,)
            zz_gammas = params[sl["zz"]]  # shape (B,)
            zz_gamma_glob = params[sl["zz_glob"]][0]
            if self.enable_echo and (sl["echo"].stop - sl["echo"].start) == 2:
                a_val = params[sl["echo"]][0]
                b_val = params[sl["echo"]][1]
            else:
                a_val = 0.0
                b_val = 0.0
            xya_betas = params[sl["xya"]]  # shape (R,)
            xya_zeta = params[sl["xya_bias"]]  # shape (4,)
            xyb_betas = params[sl["xyb"]]  # shape (M,)

            # FSN orientation (alternate sweep direction)
            forward = (layer % 2 == 0)
            sp_pairs_iter = self.spatial_pairs if forward else list(reversed(self.spatial_pairs))

            # 1) Pair-first AGP (geminal XY and pair-ZZ across spatial pairs)
            # κ_pq = sum_k s_k u_k(p) u_k(q); λ_pq = sum_k t_k u_k(p) u_k(q)
            for (p, q) in sp_pairs_iter:
                up = self.u_basis_geminal[:, p]
                uq = self.u_basis_geminal[:, q]
                kappa_pq = qml.numpy.dot(s_vec, up * uq)
                lambda_pq = qml.numpy.dot(t_vec, up * uq)
                # XY on same-spin pairs (alpha-alpha, beta-beta)
                for spin in (self.alpha, self.beta):
                    u = self._u(p, spin)
                    v = self._u(q, spin)
                    if u < self.n_spin and v < self.n_spin:
                        qml.IsingXY(phi=2.0 * kappa_pq, wires=(u, v))
                # Pair ZZ combination: (pαpβ)+(qαqβ)−(pαqβ)−(pβqα) with coefficient λ/4 each term
                pa, pb = self._u(p, self.alpha), self._u(p, self.beta)
                qa, qb = self._u(q, self.alpha), self._u(q, self.beta)
                if pa < self.n_spin and pb < self.n_spin:
                    qml.IsingZZ(phi=-0.5 * lambda_pq, wires=(pa, pb))  # + term
                if qa < self.n_spin and qb < self.n_spin:
                    qml.IsingZZ(phi=-0.5 * lambda_pq, wires=(qa, qb))  # + term
                if pa < self.n_spin and qb < self.n_spin:
                    qml.IsingZZ(phi=+0.5 * lambda_pq, wires=(pa, qb))  # - term
                if pb < self.n_spin and qa < self.n_spin:
                    qml.IsingZZ(phi=+0.5 * lambda_pq, wires=(pb, qa))  # - term

            # 2) ZZ-Jastrow with global low-rank augmentation
            for (u, v) in (self.all_qubit_pairs if forward else list(reversed(self.all_qubit_pairs))):
                pu, pv = qubit_to_spatial[u], qubit_to_spatial[v]
                dval = self._dist_sp(pu, pv)
                feats = self._phi_bins(dist_val=dval, centers=self.zz_centers, sigma=self.zz_sigma)
                phi_binned = qml.numpy.dot(zz_gammas, feats)
                phi_glob = zz_gamma_glob * self.u1_spatial[pu] * self.u1_spatial[pv]
                phi_tot = phi_binned + phi_glob
                qml.IsingZZ(phi=-0.5 * phi_tot, wires=(u, v))

            # 3) Echoed commutator (if enabled)
            if self.enable_echo and len(self.P_comm) > 0 and (abs(a_val) + abs(b_val) > 0):
                def apply_A(a_scale: float) -> None:
                    for (p, q) in self.P_comm:
                        pa, pb = self._u(p, self.alpha), self._u(p, self.beta)
                        qa, qb = self._u(q, self.alpha), self._u(q, self.beta)
                        if pa < self.n_spin and qa < self.n_spin:
                            qml.IsingZZ(phi=-0.5 * a_scale, wires=(pa, qa))
                        if pa < self.n_spin and qb < self.n_spin:
                            qml.IsingZZ(phi=-0.5 * a_scale, wires=(pa, qb))
                        if pb < self.n_spin and qa < self.n_spin:
                            qml.IsingZZ(phi=-0.5 * a_scale, wires=(pb, qa))
                        if pb < self.n_spin and qb < self.n_spin:
                            qml.IsingZZ(phi=-0.5 * a_scale, wires=(pb, qb))

                def apply_B(b_scale: float) -> None:
                    for (p, q) in self.P_comm:
                        wd = self.echo_wd[(p, q)]
                        for spin in (self.alpha, self.beta):
                            u = self._u(p, spin)
                            v = self._u(q, spin)
                            if u < self.n_spin and v < self.n_spin:
                                qml.IsingXY(phi=2.0 * b_scale * wd, wires=(u, v))

                apply_A(a_val)
                apply_B(b_val)
                apply_A(-2.0 * a_val)
                apply_B(b_val)
                apply_A(a_val)

            # 4) Spectral Gaussian XY_A with 2D bias (same-spin only, tied across spins)
            for (p, q) in sp_pairs_iter:
                theta_A = self._theta_xyA(p, q, beta_A=xya_betas, zeta_bias=xya_zeta)
                for spin in (self.alpha, self.beta):
                    u = self._u(p, spin)
                    v = self._u(q, spin)
                    if u < self.n_spin and v < self.n_spin:
                        qml.IsingXY(phi=2.0 * theta_A, wires=(u, v))

            # 5) Feature-binned Gaussian XY_B (same-spin only)
            for (p, q) in sp_pairs_iter:
                dval = self._dist_sp(p, q)
                theta_B = self._theta_xyB(dist_val=dval, beta_B=xyb_betas)
                for spin in (self.alpha, self.beta):
                    u = self._u(p, spin)
                    v = self._u(q, spin)
                    if u < self.n_spin and v < self.n_spin:
                        qml.IsingXY(phi=2.0 * theta_B, wires=(u, v))

        # End of ansatz layers
        return None
