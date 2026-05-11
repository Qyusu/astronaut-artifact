from typing import Dict, List, Optional, Tuple, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class T2DUALECHO2DIBAltAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Dual-Echo Rotating Commutator, 2D Irrep-Bias XY_A, and Alternating FSN (T2-DUALECHO-2DIB-Alt).

    Macro-layer (applied right-to-left):
        U^(ℓ) = U_XY_B^(ℓ) · U_XY_A,2D^(ℓ) · U_dual-echo^(ℓ) · U_ZZ^(ℓ) · U_pair^(ℓ)

    Hyperparameters default automatically from system size; ansatz is qubit-count independent.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        lambda_d: float = 1.0,
        eta_w: float = 0.3,
        enable_echo: Optional[bool] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Determine spin-orbital and spatial counts from available API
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

        # Hyperparameters and ranks (automatic defaults aligned with the design)
        # Geminal rank R_g (low-rank factorization on spatial pairs)
        self.R_g = 3 if self.n_spatial >= 10 else 2
        # Spectral XY_A rank R
        if self.n_spatial >= 10:
            self.R = min(6, max(3, int(np.ceil(np.sqrt(self.n_spatial)))))
        else:
            self.R = min(4, max(2, int(np.ceil(self.n_spatial ** 0.5 / 1.5))))
        # ZZ-Jastrow binned features B
        self.B = min(6, int(np.ceil(np.sqrt(self.n_spatial)) + 1))
        if self.n_spatial >= 8:
            self.B = max(self.B, 4)
        # XY_B feature bins M
        self.M = min(6, max(2, int(np.ceil(np.log2(self.n_spatial + 1)))))

        # Layer count L: 2 by default; 3 if strong correlation proxy (here R_g>2 or large N)
        if L is None:
            self.L = 3 if (self.R_g > 2 or self.n_spatial >= 12) else 2
        else:
            self.L = max(1, int(L))

        # Echo gating and weights
        if enable_echo is None:
            self.enable_echo = bool(self.R_g > 2 or self.n_spatial >= 12)
        else:
            self.enable_echo = bool(enable_echo)
        self.lambda_d = float(lambda_d)
        self.eta_w = float(eta_w)

        # Mapping helpers
        self.alpha = 0
        self.beta = 1

        # Spatial and qubit pair lists
        self.spatial_pairs: List[Tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.all_qubit_pairs: List[Tuple[int, int]] = [
            (u, v) for u in range(self.n_spin) for v in range(u + 1, self.n_spin)
        ]

        # Distance proxy over spatial lattice (linear chain)
        self.dist_sp = np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                self.dist_sp[p, q] = abs(p - q)
        if len(self.spatial_pairs) > 0:
            dvals = np.array([self.dist_sp[p, q] for (p, q) in self.spatial_pairs])
            self.d_star = float(np.median(dvals))
        else:
            self.d_star = 1.0
        # Use distance as Δε proxy when level spacings are unavailable
        self.delta_star = float(self.d_star)

        # Low-rank modes u_k (DCT-II basis surrogate)
        self.u_basis_geminal = self._build_dct_basis(R=self.R_g, n=self.n_spatial)
        # Spectral XY_A basis (reuse DCT surrogate)
        self.w_basis_xy = self._build_dct_basis(R=self.R, n=self.n_spatial)

        # Gaussian feature centers for ZZ and XY_B
        self.zz_centers, self.zz_sigma = self._gaussian_centers_sigma(K=self.B, n_spatial=self.n_spatial)
        self.xyb_centers, self.xyb_sigma = self._gaussian_centers_sigma(K=self.M, n_spatial=self.n_spatial)

        # Dual disjoint matchings over spatial orbitals (offset ring/chain matchings)
        self.P_comm_1: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.n_spatial - 1, 2)]
        self.P_comm_2: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.n_spatial - 1, 2)]
        # Distance weights per pair for each matching
        self.echo_wd_1: Dict[Tuple[int, int], float] = {}
        self.echo_wd_2: Dict[Tuple[int, int], float] = {}
        for (p, q) in self.P_comm_1:
            d = abs(p - q)
            self.echo_wd_1[(p, q)] = float(np.exp(self.lambda_d * (d - self.d_star)))
        for (p, q) in self.P_comm_2:
            d = abs(p - q)
            self.echo_wd_2[(p, q)] = float(np.exp(self.lambda_d * (d - self.d_star)))

        # Parameter layout per layer and total count
        self.layer_slices: List[Dict[str, slice]] = []
        idx = 0
        for _ in range(self.L):
            s_s = slice(idx, idx + self.R_g)
            idx += self.R_g
            t_s = slice(idx, idx + self.R_g)
            idx += self.R_g
            zz_s = slice(idx, idx + self.B)
            idx += self.B
            if self.enable_echo:
                echo_s = slice(idx, idx + 2)  # a, b
                idx += 2
            else:
                echo_s = slice(0, 0)
            xya_s = slice(idx, idx + self.R)
            idx += self.R
            xya_bias_s = slice(idx, idx + 4)  # 2D quadrant biases
            idx += 4
            xyb_s = slice(idx, idx + self.M)
            idx += self.M
            self.layer_slices.append(
                {
                    "s": s_s,
                    "t": t_s,
                    "zz": zz_s,
                    "echo": echo_s,
                    "xya": xya_s,
                    "xya_bias": xya_bias_s,
                    "xyb": xyb_s,
                }
            )
        self.n_params = idx

    def _build_dct_basis(self, R: int, n: int) -> np.ndarray:
        # Orthonormal DCT-II basis (k=1..R) over p=0..n-1
        if n <= 0:
            return np.zeros((R, 0))
        basis = np.zeros((R, n), dtype=float)
        p = np.arange(n, dtype=float)
        for k in range(1, R + 1):
            vec = np.cos(np.pi * k * (p + 0.5) / float(n))
            norm = np.linalg.norm(vec)
            basis[k - 1, :] = vec / norm if norm > 0 else vec
        return basis

    def _gaussian_centers_sigma(self, K: int, n_spatial: int) -> Tuple[np.ndarray, float]:
        # Centers over distances in [1, n_spatial-1]; shared sigma
        if n_spatial <= 1:
            return np.zeros((K,), dtype=float), 1.0
        dmin, dmax = 1.0, float(max(1, n_spatial - 1))
        centers = np.linspace(dmin, dmax, num=K, dtype=float)
        sigma = max(1.0, (dmax - dmin) / max(3.0, float(K)))
        return centers, sigma

    def _u(self, p: int, spin: int) -> int:
        # Interleaved spin mapping: (p, alpha=0) -> 2p, (p, beta=1) -> 2p+1
        return 2 * p + (spin & 1)

    def _dist_sp(self, p: int, q: int) -> float:
        return float(abs(p - q))

    def _phi_bins(self, dist_val: float, centers: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0:
            sigma = 1.0
        x = (dist_val - centers) / sigma
        return qml.numpy.exp(-0.5 * x * x)

    def _theta_xyA(self, p: int, q: int, beta_A: np.ndarray, zeta_bias: np.ndarray) -> float:
        # θ_A(p,q) via spectral product + quadrant bias in (dist, Δε) plane
        prod = qml.numpy.dot(beta_A, qml.numpy.array(self.w_basis_xy[:, p] * self.w_basis_xy[:, q]))
        dist_val = self._dist_sp(p, q)
        delta_val = dist_val  # Δε proxy
        dlt = dist_val < self.d_star
        elt = abs(delta_val) < self.delta_star
        # Quadrants order: (<d*,<Δ*), (<d*,≥Δ*), (≥d*,<Δ*), (≥d*,≥Δ*)
        idx = (0 if dlt else 2) + (0 if elt else 1)
        return prod + zeta_bias[idx]

    def _theta_xyB(self, dist_val: float, beta_B: np.ndarray) -> float:
        feats = self._phi_bins(dist_val=dist_val, centers=self.xyb_centers, sigma=self.xyb_sigma)
        return qml.numpy.dot(beta_B, feats)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-DUALECHO-2DIB-Alt ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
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

        qubit_to_spatial = [u // 2 for u in range(self.n_spin)]

        for layer in range(self.L):
            sl = self.layer_slices[layer]
            # Unpack layer parameters (do not modify the array 'params')
            s_vec = params[sl["s"]]
            t_vec = params[sl["t"]]
            zz_gammas = params[sl["zz"]]
            if self.enable_echo and (sl["echo"].stop - sl["echo"].start) == 2:
                a_val = params[sl["echo"]][0]
                b_val = params[sl["echo"]][1]
            else:
                a_val = 0.0
                b_val = 0.0
            xya_beta = params[sl["xya"]]
            xya_zeta = params[sl["xya_bias"]]
            xyb_beta = params[sl["xyb"]]

            # Alternate FSN orientation across layers
            forward = (layer % 2 == 0)
            sp_pairs_iter = self.spatial_pairs if forward else list(reversed(self.spatial_pairs))

            # 1) Pair-first AGP: same-spin XY with low-rank amplitude, plus pair-ZZ combination
            for (p, q) in sp_pairs_iter:
                up = self.u_basis_geminal[:, p]
                uq = self.u_basis_geminal[:, q]
                # Low-rank coefficients: κ_pq, λ_pq
                kappa_pq = qml.numpy.dot(s_vec, qml.numpy.array(up * uq))
                lambda_pq = qml.numpy.dot(t_vec, qml.numpy.array(up * uq))
                # XY on same-spin pairs (alpha-alpha, beta-beta)
                for spin in (self.alpha, self.beta):
                    u = self._u(p, spin)
                    v = self._u(q, spin)
                    if u < self.n_spin and v < self.n_spin:
                        qml.IsingXY(phi=2.0 * kappa_pq, wires=(u, v))
                # Pair-ZZ terms: (pαpβ)+(qαqβ)−(pαqβ)−(pβqα), each with λ/4
                pa, pb = self._u(p, self.alpha), self._u(p, self.beta)
                qa, qb = self._u(q, self.alpha), self._u(q, self.beta)
                if pa < self.n_spin and pb < self.n_spin:
                    qml.IsingZZ(phi=-0.5 * lambda_pq, wires=(pa, pb))
                if qa < self.n_spin and qb < self.n_spin:
                    qml.IsingZZ(phi=-0.5 * lambda_pq, wires=(qa, qb))
                if pa < self.n_spin and qb < self.n_spin:
                    qml.IsingZZ(phi=+0.5 * lambda_pq, wires=(pa, qb))
                if pb < self.n_spin and qa < self.n_spin:
                    qml.IsingZZ(phi=+0.5 * lambda_pq, wires=(pb, qa))

            # 2) Irrep-aware ZZ-Jastrow (global fallback): distance-binned features
            for (u, v) in (self.all_qubit_pairs if forward else list(reversed(self.all_qubit_pairs))):
                pu, pv = qubit_to_spatial[u], qubit_to_spatial[v]
                dval = self._dist_sp(pu, pv)
                feats = self._phi_bins(dist_val=dval, centers=self.zz_centers, sigma=self.zz_sigma)
                phi_tot = qml.numpy.dot(zz_gammas, feats)
                qml.IsingZZ(phi=-0.5 * phi_tot, wires=(u, v))

            # 3) Dual-echo rotating commutator (two matchings applied consecutively)
            if self.enable_echo and (abs(a_val) + abs(b_val) > 0) and (len(self.P_comm_1) + len(self.P_comm_2) > 0):
                matchings = [self.P_comm_1, self.P_comm_2]
                wds = [self.echo_wd_1, self.echo_wd_2]
                # Rotate order across layers for coverage
                if layer % 2 == 1:
                    matchings = matchings[::-1]
                    wds = wds[::-1]

                def apply_A(matching: List[Tuple[int, int]], a_scale: float) -> None:
                    for (p, q) in matching:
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

                def apply_B(matching: List[Tuple[int, int]], weights: Dict[Tuple[int, int], float], b_scale: float) -> None:
                    for (p, q) in matching:
                        wd = float(weights[(p, q)])
                        for spin in (self.alpha, self.beta):
                            u = self._u(p, spin)
                            v = self._u(q, spin)
                            if u < self.n_spin and v < self.n_spin:
                                qml.IsingXY(phi=2.0 * b_scale * wd, wires=(u, v))

                for matching, weights in zip(matchings, wds):
                    apply_A(matching, a_val)
                    apply_B(matching, weights, b_val)
                    apply_A(matching, -2.0 * a_val)
                    apply_B(matching, weights, b_val)
                    apply_A(matching, a_val)

            # 4) XY_A with 2D bias (same-spin, tied across spins)
            for (p, q) in sp_pairs_iter:
                theta_A = self._theta_xyA(p, q, beta_A=xya_beta, zeta_bias=xya_zeta)
                for spin in (self.alpha, self.beta):
                    u = self._u(p, spin)
                    v = self._u(q, spin)
                    if u < self.n_spin and v < self.n_spin:
                        qml.IsingXY(phi=2.0 * theta_A, wires=(u, v))

            # 5) XY_B feature-binned (same-spin)
            for (p, q) in sp_pairs_iter:
                dval = self._dist_sp(p, q)
                theta_B = self._theta_xyB(dist_val=dval, beta_B=xyb_beta)
                for spin in (self.alpha, self.beta):
                    u = self._u(p, spin)
                    v = self._u(q, spin)
                    if u < self.n_spin and v < self.n_spin:
                        qml.IsingXY(phi=2.0 * theta_B, wires=(u, v))

        return None
