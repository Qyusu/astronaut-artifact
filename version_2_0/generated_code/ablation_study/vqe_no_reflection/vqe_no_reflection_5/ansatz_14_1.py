from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
import warnings

# Silence deprecation warnings related to numpy __array_wrap__
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar",
    category=DeprecationWarning,
)


class T2RotDWCommQRZMBOnAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Rotating Weighted Commutator, Orthonormalized XY_A with Zero-Mean Bias,
    and Gated On-Site Jastrow (T2-RotDWComm-QR-ZMB-On).

    This implementation is device- and system-size independent. It auto-configures features,
    block structure (single irrep-safe fallback), distances, and spectral surrogates from indices
    when chemistry data is not provided.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        depth (Optional[int], default=None): number of macro-layers L. If None, chosen per idea rules
            using proxy HOMO-LUMO gap and geminal rank.
        max_rank_geminal (Optional[int], default=None): cap for geminal rank R_g. If None, set per rules
            (<=6 if N_spatial>=10 else <=4).
        enable_comm_gate (Optional[bool], default=None): force enable/disable the rotating commutator.
            If None, auto (enabled if gap<=0.25 Eh or R_g>2).
        enable_on_site (Optional[bool], default=None): force enable/disable gated on-site Jastrow.
            If None, auto (enabled if gap>=0.35 Eh and R_g==2).
        lambda_d (float, default=1.0): distance exponent for commutator weight w_d.
        seed (int, default=1234): deterministic tie-breaker for internal ordering.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: Optional[int] = None,
        max_rank_geminal: Optional[int] = None,
        enable_comm_gate: Optional[bool] = None,
        enable_on_site: Optional[bool] = None,
        lambda_d: float = 1.0,
        seed: int = 1234,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.electrons: int = max(0, int(self.hamiltonian.get_electrons()))
        self.lambda_d = float(lambda_d)
        self.seed = int(seed)

        # spin-orbital mapping (alpha=2p, beta=2p+1)
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Spatial pairs (p<q) and simple 1D chain distances as a robust fallback
        self.pairs_spatial: List[Tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.n_pairs: int = len(self.pairs_spatial)
        # distances in arbitrary units (index distance); used for features and gating
        self.dists = qml.numpy.array(
            [abs(p - q) for (p, q) in self.pairs_spatial], requires_grad=False
        )
        self.dist_max = float(qml.numpy.max(self.dists)) if self.n_pairs > 0 else 1.0
        self.dist_med = float(qml.numpy.median(self.dists)) if self.n_pairs > 0 else 1.0

        # Proxy orbital energies (monotone ladder). HOMO-LUMO gap proxy in Eh units
        self.orb_energies = qml.numpy.linspace(-1.0, 1.0, self.n_spatial, requires_grad=False)
        homo_index = max(0, min(self.n_spatial - 1, self.electrons // 2 - 1))
        lumo_index = max(0, min(self.n_spatial - 1, homo_index + 1))
        self.gap_proxy = float(
            abs(self.orb_energies[lumo_index] - self.orb_energies[homo_index])
            if self.n_spatial > 1 and self.electrons >= 2
            else 1.0
        )

        # XY_A feature construction (W columns) and bias B_diff
        W_cols = self._build_W_xy_features()
        B_diff_col = self._build_bias_diff()

        # Determine geminal rank R_g from a simple pair kernel and rules
        self.R_g = self._select_geminal_rank(max_rank_geminal)

        # Determine XY_A rank R (excluding bias), per rules using SVD energy capture
        self.R_xyA, self.Q_xyA = self._orthonormalize_W_with_bias(W_cols, B_diff_col)

        # Determine ZZ basis size B and XY_B basis size M per rules
        self.B = self._select_B()
        self.M = max(1, min(6, int(math.ceil(math.log2(self.n_spatial)))) if self.n_spatial > 1 else 1)

        # Build ZZ and XY_B basis feature matrices for all spatial pairs
        self.Phi_ZZ_same, self.Phi_ZZ_cross = self._build_ZZ_features(self.B)
        self.Psi_XYB = self._build_XYB_features(self.M)

        # Commutator matchings P1/P2 and per-pair weights w_d
        self.P_comm_1, self.P_comm_2, self.wd_map = self._build_commutator_specs()

        # Decide gates and depth per idea
        comm_auto = (self.gap_proxy <= 0.25) or (self.R_g > 2)
        on_auto = (self.gap_proxy >= 0.35) and (self.R_g == 2)
        self.enable_comm_gate = bool(comm_auto if enable_comm_gate is None else enable_comm_gate)
        self.enable_on_site = bool(on_auto if enable_on_site is None else enable_on_site)
        if depth is not None:
            self.L = int(max(1, depth))
        else:
            self.L = 3 if self.enable_comm_gate else 2

        # Precompute geminal pair basis S_pair (n_pairs x R_g): u_k(p)u_k(q)
        self.U_modes = self._compute_geminal_modes(self.R_g)
        if self.R_g > 0:
            S_pair = []
            for (p, q) in self.pairs_spatial:
                S_pair.append([self.U_modes[p, k] * self.U_modes[q, k] for k in range(self.R_g)])
            self.S_pair = qml.numpy.array(S_pair, requires_grad=False)
        else:
            self.S_pair = qml.numpy.zeros((self.n_pairs, 0), requires_grad=False)

        # Orientation flags for alternating XY_A/B sweeps per layer
        self.layer_orient = [
            False if (ell % 2 == 0) else True for ell in range(self.L)
        ]  # False: forward, True: reverse

        # Build parameter layout per layer and count total params
        self.param_layout: List[Dict[str, Tuple[int, int]]] = []
        self.n_params: int = 0
        for ell in range(self.L):
            start = self.n_params
            layout: Dict[str, Tuple[int, int]] = {}

            # Geminal s_k, t_k
            layout["s_slice"] = (start, start + self.R_g)
            start += self.R_g
            layout["t_slice"] = (start, start + self.R_g)
            start += self.R_g

            # ZZ Jastrow gammas: same-spin and cross-spin
            layout["zz_same_slice"] = (start, start + self.B)
            start += self.B
            layout["zz_cross_slice"] = (start, start + self.B)
            start += self.B

            # On-site eta if enabled
            if self.enable_on_site:
                layout["eta_idx"] = (start, start + 1)
                start += 1

            # Commutator angles a, b if enabled
            if self.enable_comm_gate:
                layout["comm_a_idx"] = (start, start + 1)
                start += 1
                layout["comm_b_idx"] = (start, start + 1)
                start += 1

            # XY_A coefficients (R_xyA + 1 bias)
            xyA_count = self.R_xyA + 1
            layout["xyA_slice"] = (start, start + xyA_count)
            start += xyA_count

            # XY_B coefficients
            layout["xyB_slice"] = (start, start + self.M)
            start += self.M

            self.param_layout.append(layout)
            self.n_params = start

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-RotDWComm-QR-ZMB-On ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Do not reassign `params`.
        """
        # Prepare |HF> reference by occupying lowest-energy spin-orbitals
        occ = min(self.electrons, self.n_qubits)
        for w in range(occ):
            qml.PauliX(wires=w)

        # Apply macro-layers (right-to-left convention; we follow programming order L layers)
        for ell in range(self.L):
            layout = self.param_layout[ell]
            orient_reverse = self.layer_orient[ell]

            # 1) Pair-first AGP with independent kappa (s_k) and lambda (t_k)
            s_slice = layout["s_slice"]
            t_slice = layout["t_slice"]
            s_vec = params[s_slice[0] : s_slice[1]] if self.R_g > 0 else qml.numpy.array([])
            t_vec = params[t_slice[0] : t_slice[1]] if self.R_g > 0 else qml.numpy.array([])

            if self.R_g > 0 and self.n_pairs > 0:
                kappa_pq = self.S_pair @ s_vec  # shape (n_pairs,)
                lambda_pq = self.S_pair @ t_vec
            else:
                kappa_pq = qml.numpy.zeros((self.n_pairs,))
                lambda_pq = qml.numpy.zeros((self.n_pairs,))

            pair_indices = range(self.n_pairs - 1, -1, -1) if orient_reverse else range(self.n_pairs)
            for idx in pair_indices:
                p, q = self.pairs_spatial[idx]
                a_p, b_p = self.alpha(p), self.beta(p)
                a_q, b_q = self.alpha(q), self.beta(q)

                kappa = kappa_pq[idx]
                # exp(i kappa (XX+YY)/2) for alpha and beta -> phi = -kappa
                qml.IsingXX(phi=-kappa, wires=[a_p, a_q])
                qml.IsingYY(phi=-kappa, wires=[a_p, a_q])
                qml.IsingXX(phi=-kappa, wires=[b_p, b_q])
                qml.IsingYY(phi=-kappa, wires=[b_p, b_q])

                lam = lambda_pq[idx]
                # exp(i lam/4 * ZpαZpβ) -> phi = -lam/2
                qml.IsingZZ(phi=-(lam / 2.0), wires=[a_p, b_p])
                qml.IsingZZ(phi=-(lam / 2.0), wires=[a_q, b_q])
                # exp(-i lam/4 * ZpαZqβ) -> phi = +lam/2
                qml.IsingZZ(phi=(lam / 2.0), wires=[a_p, b_q])
                qml.IsingZZ(phi=(lam / 2.0), wires=[b_p, a_q])

            # 2) Irrep-aware ZZ-Jastrow with gated on-site term
            zz_same_slice = layout["zz_same_slice"]
            zz_cross_slice = layout["zz_cross_slice"]
            gamma_same = params[zz_same_slice[0] : zz_same_slice[1]]
            gamma_cross = params[zz_cross_slice[0] : zz_cross_slice[1]]

            if self.n_pairs > 0:
                phi_same = self.Phi_ZZ_same @ gamma_same  # shape (n_pairs,)
                phi_cross = self.Phi_ZZ_cross @ gamma_cross
            else:
                phi_same = qml.numpy.zeros((self.n_pairs,))
                phi_cross = qml.numpy.zeros((self.n_pairs,))

            for idx in pair_indices:
                p, q = self.pairs_spatial[idx]
                a_p, b_p = self.alpha(p), self.beta(p)
                a_q, b_q = self.alpha(q), self.beta(q)
                # exp(i phi/4 Z Z) -> phi_ising = -phi/2
                phi_s = -0.5 * phi_same[idx]
                qml.IsingZZ(phi=phi_s, wires=[a_p, a_q])
                qml.IsingZZ(phi=phi_s, wires=[b_p, b_q])
                phi_c = -0.5 * phi_cross[idx]
                qml.IsingZZ(phi=phi_c, wires=[a_p, b_q])
                qml.IsingZZ(phi=phi_c, wires=[b_p, a_q])

            if self.enable_on_site and ("eta_idx" in layout):
                eta = params[layout["eta_idx"][0]]
                # exp(i eta ZαZβ) -> IsingZZ(phi=-2*eta)
                for p in (range(self.n_spatial - 1, -1, -1) if orient_reverse else range(self.n_spatial)):
                    qml.IsingZZ(phi=-2.0 * eta, wires=[self.alpha(p), self.beta(p)])

            # 3) Rotating distance-weighted commutator
            if self.enable_comm_gate and ("comm_a_idx" in layout) and ("comm_b_idx" in layout):
                a = params[layout["comm_a_idx"][0]]
                b = params[layout["comm_b_idx"][0]]
                P_comm = self.P_comm_1 if (ell % 2 == 0) else self.P_comm_2

                # Apply exp(i a A): for each selected pair and each spin combination, phi = -a/2
                for (p, q) in P_comm if not orient_reverse else reversed(P_comm):
                    a_p, b_p = self.alpha(p), self.beta(p)
                    a_q, b_q = self.alpha(q), self.beta(q)
                    phiA = -(a / 2.0)
                    qml.IsingZZ(phi=phiA, wires=[a_p, a_q])
                    qml.IsingZZ(phi=phiA, wires=[a_p, b_q])
                    qml.IsingZZ(phi=phiA, wires=[b_p, a_q])
                    qml.IsingZZ(phi=phiA, wires=[b_p, b_q])

                # Apply exp(i b B_w): for each pair and spin, XX and YY with weight w_d
                for (p, q) in P_comm if not orient_reverse else reversed(P_comm):
                    w = self.wd_map[(p, q)]
                    theta = -b * w
                    a_p, b_p = self.alpha(p), self.beta(p)
                    a_q, b_q = self.alpha(q), self.beta(q)
                    qml.IsingXX(phi=theta, wires=[a_p, a_q])
                    qml.IsingYY(phi=theta, wires=[a_p, a_q])
                    qml.IsingXX(phi=theta, wires=[b_p, b_q])
                    qml.IsingYY(phi=theta, wires=[b_p, b_q])

                # Apply exp(-i a A): reverse sign -> phi = +a/2
                for (p, q) in P_comm if orient_reverse else reversed(P_comm):
                    a_p, b_p = self.alpha(p), self.beta(p)
                    a_q, b_q = self.alpha(q), self.beta(q)
                    phiA = (a / 2.0)
                    qml.IsingZZ(phi=phiA, wires=[a_p, a_q])
                    qml.IsingZZ(phi=phiA, wires=[a_p, b_q])
                    qml.IsingZZ(phi=phiA, wires=[b_p, a_q])
                    qml.IsingZZ(phi=phiA, wires=[b_p, b_q])

            # 4) Orthonormalized XY_A with zero-mean two-scale bias
            xyA_slice = layout["xyA_slice"]
            gamma_xyA = params[xyA_slice[0] : xyA_slice[1]]  # length R_xyA + 1
            if self.n_pairs > 0:
                # First R_xyA columns are W-orthonormal, last column is orthonormalized bias
                thetaA = self.Q_xyA @ gamma_xyA  # shape (n_pairs,)
            else:
                thetaA = qml.numpy.zeros((self.n_pairs,))

            for idx in pair_indices:
                p, q = self.pairs_spatial[idx]
                a_p, b_p = self.alpha(p), self.beta(p)
                a_q, b_q = self.alpha(q), self.beta(q)
                th = -thetaA[idx]
                qml.IsingXX(phi=th, wires=[a_p, a_q])
                qml.IsingYY(phi=th, wires=[a_p, a_q])
                qml.IsingXX(phi=th, wires=[b_p, b_q])
                qml.IsingYY(phi=th, wires=[b_p, b_q])

            # 5) Feature-binned XY_B
            xyB_slice = layout["xyB_slice"]
            beta_B = params[xyB_slice[0] : xyB_slice[1]]  # length M
            if self.n_pairs > 0:
                thetaB = self.Psi_XYB @ beta_B
            else:
                thetaB = qml.numpy.zeros((self.n_pairs,))

            for idx in pair_indices:
                p, q = self.pairs_spatial[idx]
                a_p, b_p = self.alpha(p), self.beta(p)
                a_q, b_q = self.alpha(q), self.beta(q)
                th = -thetaB[idx]
                qml.IsingXX(phi=th, wires=[a_p, a_q])
                qml.IsingYY(phi=th, wires=[a_p, a_q])
                qml.IsingXX(phi=th, wires=[b_p, b_q])
                qml.IsingYY(phi=th, wires=[b_p, b_q])

    # -------------------- Internal helpers --------------------
    def _build_W_xy_features(self) -> qml.numpy.ndarray:
        # Basic W columns from distances and energy differences
        if self.n_pairs == 0:
            return qml.numpy.zeros((0, 1), requires_grad=False)
        d = self.dists
        dmax = max(1e-9, self.dist_max)
        # Energy difference proxy per pair
        dE = []
        for (p, q) in self.pairs_spatial:
            dE.append(abs(float(self.orb_energies[q] - self.orb_energies[p])))
        dE = qml.numpy.array(dE, requires_grad=False)
        dEmax = float(qml.numpy.max(dE)) if self.n_pairs > 0 else 1.0
        dEmax = max(dEmax, 1e-9)

        # Columns
        col0 = qml.numpy.ones_like(d)
        col1 = qml.numpy.exp(-d)
        col2 = d / dmax
        col3 = qml.numpy.exp(-dE)
        col4 = (d / dmax) * qml.numpy.exp(-d)
        cols = qml.numpy.stack([col0, col1, col2, col3, col4], axis=1)
        return cols

    def _build_bias_diff(self) -> qml.numpy.ndarray:
        # Zero-mean two-scale bias per idea
        if self.n_pairs == 0:
            return qml.numpy.zeros((0, 1), requires_grad=False)
        d = self.dists
        dstar = self.dist_med
        short_mask = d < dstar
        n_short = int(qml.numpy.sum(short_mask))
        n_long = int(self.n_pairs - n_short)
        n_tot = max(1, self.n_pairs)
        w_short = (n_long / n_tot) if n_tot > 0 else 0.0
        w_long = -(n_short / n_tot) if n_tot > 0 else 0.0
        B = qml.numpy.where(short_mask, w_short, w_long)
        return qml.numpy.reshape(B, (self.n_pairs, 1))

    def _select_geminal_rank(self, max_rank_geminal: Optional[int]) -> int:
        # Proxy pair metric matrix (|J-K| surrogate) using 1/(1+|p-q|)
        if self.n_spatial <= 1:
            return 0
        K = qml.numpy.zeros((self.n_spatial, self.n_spatial), requires_grad=False)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                K[p, q] = 1.0 / (1.0 + abs(p - q))
        # eigen-decomposition
        w, _ = qml.numpy.linalg.eigh(K)
        w = qml.numpy.flip(qml.numpy.sort(qml.numpy.real(w)))
        total = float(qml.numpy.sum(w))
        if total <= 0:
            return 1
        # thresholds and caps
        if self.n_spatial >= 10:
            target_frac, cap = 0.99, 6
        else:
            target_frac, cap = 0.95, 4
        if max_rank_geminal is not None:
            cap = int(max(1, max_rank_geminal))
        cum = 0.0
        Rg = 0
        for eig in w:
            if Rg >= cap:
                break
            cum += float(eig)
            Rg += 1
            if cum / total >= target_frac:
                break
        Rg = max(1, Rg)
        return Rg

    def _orthonormalize_W_with_bias(
        self, W_cols: qml.numpy.ndarray, B_bias: qml.numpy.ndarray
    ) -> Tuple[int, qml.numpy.ndarray]:
        # Determine R from SVD energy capture on W only, with floors/caps
        if self.n_pairs == 0:
            return 0, qml.numpy.zeros((0, 1), requires_grad=False)
        W = W_cols
        # SVD spectrum
        U, S, VT = qml.numpy.linalg.svd(W, full_matrices=False)
        svals = qml.numpy.real(S)
        total = float(qml.numpy.sum(svals ** 2))
        if self.n_spatial >= 10:
            target_frac, cap = 0.99, 6
        else:
            target_frac, cap = 0.95, 4
        # Flatness check s_R/s_1>0.6 -> enforce >=99% if N_spatial>=10 (already reflected above)
        # Choose minimal R to reach target
        cum = 0.0
        R = 0
        for sv in svals:
            if R >= cap:
                break
            cum += float(sv ** 2)
            R += 1
            if cum / total >= target_frac:
                break
        R = max(2, R)
        # Orthonormalize first R columns of W, then append B_bias and orthonormalize against W
        WR = W[:, :R]
        # QR for WR
        Qw, _ = qml.numpy.linalg.qr(WR)
        # Orthonormalize bias against Qw by Gram-Schmidt
        b = qml.numpy.squeeze(B_bias)
        # remove projections
        for j in range(Qw.shape[1]):
            proj = float(qml.numpy.dot(Qw[:, j], b))
            b = b - proj * Qw[:, j]
        nb = float(qml.numpy.linalg.norm(b))
        if nb < 1e-10:
            # fallback to normalized original bias
            b = qml.numpy.squeeze(B_bias)
            nb = float(qml.numpy.linalg.norm(b))
            if nb < 1e-12:
                b = qml.numpy.zeros_like(b)
                nb = 1.0
        qb = b / nb
        Q_full = qml.numpy.concatenate([Qw, qml.numpy.reshape(qb, (self.n_pairs, 1))], axis=1)
        return R, qml.numpy.array(Q_full, requires_grad=False)

    def _select_B(self) -> int:
        if self.n_spatial >= 8:
            B = max(4, min(6, int(math.ceil(math.sqrt(self.n_spatial))) + 1))
        else:
            B = min(6, int(math.ceil(math.sqrt(self.n_spatial))) + 1)
            B = max(2, B)
        return B

    def _build_ZZ_features(self, B: int) -> Tuple[qml.numpy.ndarray, qml.numpy.ndarray]:
        # Build Φ_b(dist, Δε) for same-spin and cross-spin sets (tied per block, separate sets)
        if self.n_pairs == 0:
            return (
                qml.numpy.zeros((0, B), requires_grad=False),
                qml.numpy.zeros((0, B), requires_grad=False),
            )
        d = self.dists
        dmax = max(1e-9, self.dist_max)
        d_norm = d / dmax
        dE = []
        for (p, q) in self.pairs_spatial:
            dE.append(abs(float(self.orb_energies[q] - self.orb_energies[p])))
        dE = qml.numpy.array(dE, requires_grad=False)
        dEmax = float(qml.numpy.max(dE)) if self.n_pairs > 0 else 1.0
        dEmax = max(dEmax, 1e-9)
        e_norm = dE / dEmax

        cols: List[qml.numpy.ndarray] = []
        # Create up to 6 features
        cols.append(qml.numpy.ones_like(d))  # 1
        if B >= 2:
            cols.append(qml.numpy.exp(-d))  # exp(-dist)
        if B >= 3:
            cols.append(d_norm)  # dist normalized
        if B >= 4:
            cols.append(qml.numpy.exp(-dE))  # exp(-Δε)
        if B >= 5:
            cols.append(d_norm * qml.numpy.exp(-d))  # mixed
        if B >= 6:
            cols.append(e_norm)  # normalized Δε
        Phi = qml.numpy.stack(cols[:B], axis=1)
        # same and cross use identical basis structure (separate coefficients)
        return qml.numpy.array(Phi, requires_grad=False), qml.numpy.array(Phi, requires_grad=False)

    def _build_XYB_features(self, M: int) -> qml.numpy.ndarray:
        # Feature-binned basis Ψ_m from distance quantile RBFs and Δε bins
        if self.n_pairs == 0:
            return qml.numpy.zeros((0, M), requires_grad=False)
        d = self.dists
        # RBF centers at quantiles
        qs = qml.numpy.linspace(0.1, 0.9, max(1, M), requires_grad=False)
        centers = qml.numpy.quantile(d, qs) if self.n_pairs > 0 else qml.numpy.array([self.dist_med])
        width = max(1.0, self.dist_med) / 1.5
        feats = []
        for m in range(M):
            c = float(centers[m]) if m < len(centers) else float(self.dist_med)
            feats.append(qml.numpy.exp(-((d - c) ** 2) / (2.0 * width ** 2)))
        Psi = qml.numpy.stack(feats[:M], axis=1)
        return qml.numpy.array(Psi, requires_grad=False)

    def _build_commutator_specs(
        self,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
        # Two disjoint matchings on the 1D chain as a robust proxy for maximum-weight
        P1: List[Tuple[int, int]] = []
        P2: List[Tuple[int, int]] = []
        for p in range(0, self.n_spatial - 1, 2):
            P1.append((p, p + 1))
        for p in range(1, self.n_spatial - 1, 2):
            P2.append((p, p + 1))
        # Distance-weight w_d(p,q)=exp(lambda_d*(dist-d*))
        wd: Dict[Tuple[int, int], float] = {}
        for (p, q) in set(P1 + P2):
            dist = abs(p - q)
            wd[(p, q)] = math.exp(self.lambda_d * (dist - self.dist_med))
        return P1, P2, wd

    def _compute_geminal_modes(self, Rg: int) -> qml.numpy.ndarray:
        # Eigenvectors of the kernel K[p,q]=1/(1+|p-q|) as proxy modes u_k(p)
        if Rg <= 0 or self.n_spatial <= 0:
            return qml.numpy.zeros((self.n_spatial, 0), requires_grad=False)
        K = qml.numpy.zeros((self.n_spatial, self.n_spatial), requires_grad=False)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                K[p, q] = 1.0 / (1.0 + abs(p - q))
        w, V = qml.numpy.linalg.eigh(K)
        # sort descending
        idx = qml.numpy.argsort(qml.numpy.real(w))[::-1]
        V = qml.numpy.real(V[:, idx])
        U_modes = V[:, :Rg]
        # normalize columns
        for k in range(U_modes.shape[1]):
            norm = float(qml.numpy.linalg.norm(U_modes[:, k]))
            if norm > 1e-12:
                U_modes[:, k] = U_modes[:, k] / norm
        return qml.numpy.array(U_modes, requires_grad=False)
