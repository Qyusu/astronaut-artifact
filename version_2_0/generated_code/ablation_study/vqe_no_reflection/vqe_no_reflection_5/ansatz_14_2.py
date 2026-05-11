from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
import warnings

# Suppress NumPy deprecation warnings related to __array_wrap__
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=FutureWarning,
)


class T2RotNDWCommQRZMBAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone with Rotating Normalized Distance-Weighted Commutator and
    Orthonormalized XY_A Zero-Mean Bias (T2-RotNDWComm-QR-ZMB).

    Device- and size-independent; auto-configures ranks, features, and matchings
    from indices/distances when integrals are unavailable.

    Args:
        device (BaseDevice): target device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        depth (Optional[int], default=None): number of macro-layers L; if None, chosen by rules
        max_rank_geminal (Optional[int], default=None): cap for geminal rank R_g; if None, rule-based
        enable_comm_gate (Optional[bool], default=None): force commutator on/off; None for auto
        lambda_d (float, default=1.0): distance exponent for commutator weight w_d
        seed (int, default=1234): deterministic tie-break for internal ordering
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: Optional[int] = None,
        max_rank_geminal: Optional[int] = None,
        enable_comm_gate: Optional[bool] = None,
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

        # spin mapping (alpha=2p, beta=2p+1)
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # spatial pairs and simple index distances (robust fallback)
        self.pairs_spatial: List[Tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.n_pairs: int = len(self.pairs_spatial)
        self.dists = qml.numpy.array(
            [abs(p - q) for (p, q) in self.pairs_spatial], requires_grad=False
        )
        self.dist_max = float(qml.numpy.max(self.dists)) if self.n_pairs > 0 else 1.0
        self.dist_med = float(qml.numpy.median(self.dists)) if self.n_pairs > 0 else 1.0

        # proxy orbital energies for Δε features & gap
        self.orb_energies = qml.numpy.linspace(-1.0, 1.0, self.n_spatial, requires_grad=False)
        homo_index = max(0, min(self.n_spatial - 1, self.electrons // 2 - 1))
        lumo_index = max(0, min(self.n_spatial - 1, homo_index + 1))
        self.gap_proxy = float(
            abs(self.orb_energies[lumo_index] - self.orb_energies[homo_index])
            if self.n_spatial > 1 and self.electrons >= 2
            else 1.0
        )

        # XY_A raw features and zero-mean bias
        W_cols = self._build_W_xy_features()
        B_diff_col = self._build_bias_diff()

        # geminal rank selection
        self.R_g = self._select_geminal_rank(max_rank_geminal=max_rank_geminal)

        # orthonormalize XY_A with bias; determine R_xyA and Q matrix (n_pairs x (R_xyA+1))
        self.R_xyA, self.Q_xyA = self._orthonormalize_W_with_bias(W_cols=W_cols, B_bias=B_diff_col)

        # ZZ basis size B and XY_B basis size M
        self.B = self._select_B()
        self.M = max(1, min(6, int(math.ceil(math.log2(self.n_spatial)))) if self.n_spatial > 1 else 1)

        # build ZZ and XY_B feature matrices
        self.Phi_ZZ_same, self.Phi_ZZ_cross = self._build_ZZ_features(B=self.B)
        self.Psi_XYB = self._build_XYB_features(M=self.M)

        # commutator matchings and weights; and Frobenius norms for normalization
        (
            self.P_comm_1,
            self.P_comm_2,
            self.wd_map,
            self.A_norm_P1,
            self.Bw_norm_P1,
            self.A_norm_P2,
            self.Bw_norm_P2,
        ) = self._build_commutator_specs_and_norms()

        # gate decisions and depth
        comm_auto = (self.gap_proxy <= 0.25) or (self.R_g > 2)
        self.enable_comm_gate = bool(comm_auto if enable_comm_gate is None else enable_comm_gate)
        if depth is not None:
            self.L = int(max(1, depth))
        else:
            self.L = 3 if self.enable_comm_gate else 2

        # geminal modes u_k from eigenvectors of proxy kernel
        self.U_modes = self._compute_geminal_modes(Rg=self.R_g)
        if self.R_g > 0:
            S_pair = []
            for (p, q) in self.pairs_spatial:
                S_pair.append([self.U_modes[p, k] * self.U_modes[q, k] for k in range(self.R_g)])
            self.S_pair = qml.numpy.array(S_pair, requires_grad=False)
        else:
            self.S_pair = qml.numpy.zeros((self.n_pairs, 0), requires_grad=False)

        # alternate orientation for XY_A/XY_B sweeps across layers
        self.layer_orient = [False if (ell % 2 == 0) else True for ell in range(self.L)]

        # parameter layout and count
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

            # Commutator a, b if enabled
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
        """Define the T2-RotNDWComm-QR-ZMB ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Prepare |HF> by occupying the lowest-energy spin-orbitals
        occ = min(self.electrons, self.n_qubits)
        for w in range(occ):
            qml.PauliX(wires=w)

        # Apply macro-layers
        for ell in range(self.L):
            layout = self.param_layout[ell]
            orient_reverse = self.layer_orient[ell]

            # 1) Pair-first AGP U_pair
            s_slice = layout["s_slice"]
            t_slice = layout["t_slice"]
            s_vec = params[s_slice[0] : s_slice[1]] if self.R_g > 0 else qml.numpy.array([])
            t_vec = params[t_slice[0] : t_slice[1]] if self.R_g > 0 else qml.numpy.array([])

            if self.R_g > 0 and self.n_pairs > 0:
                kappa_pq = self.S_pair @ s_vec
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
                # exp(i kappa (XX+YY)/2) -> IsingXY(phi=2*kappa)
                qml.IsingXY(phi=2.0 * kappa, wires=[a_p, a_q])
                qml.IsingXY(phi=2.0 * kappa, wires=[b_p, b_q])

                lam = lambda_pq[idx]
                # exp(i lam/4 Z Z) -> IsingZZ(phi = -lam/2)
                qml.IsingZZ(phi=-(lam / 2.0), wires=[a_p, b_p])
                qml.IsingZZ(phi=-(lam / 2.0), wires=[a_q, b_q])
                qml.IsingZZ(phi=(lam / 2.0), wires=[a_p, b_q])
                qml.IsingZZ(phi=(lam / 2.0), wires=[b_p, a_q])

            # 2) ZZ-Jastrow U_ZZ
            zz_same_slice = layout["zz_same_slice"]
            zz_cross_slice = layout["zz_cross_slice"]
            gamma_same = params[zz_same_slice[0] : zz_same_slice[1]]
            gamma_cross = params[zz_cross_slice[0] : zz_cross_slice[1]]

            if self.n_pairs > 0:
                phi_same = self.Phi_ZZ_same @ gamma_same
                phi_cross = self.Phi_ZZ_cross @ gamma_cross
            else:
                phi_same = qml.numpy.zeros((self.n_pairs,))
                phi_cross = qml.numpy.zeros((self.n_pairs,))

            for idx in pair_indices:
                p, q = self.pairs_spatial[idx]
                a_p, b_p = self.alpha(p), self.beta(p)
                a_q, b_q = self.alpha(q), self.beta(q)
                # exp(i phi/4 Z Z) -> IsingZZ(phi = -phi/2)
                qml.IsingZZ(phi=-0.5 * phi_same[idx], wires=[a_p, a_q])
                qml.IsingZZ(phi=-0.5 * phi_same[idx], wires=[b_p, b_q])
                qml.IsingZZ(phi=-0.5 * phi_cross[idx], wires=[a_p, b_q])
                qml.IsingZZ(phi=-0.5 * phi_cross[idx], wires=[b_p, a_q])

            # 3) Rotating, normalized distance-weighted commutator (gated)
            if self.enable_comm_gate and ("comm_a_idx" in layout) and ("comm_b_idx" in layout):
                a = params[layout["comm_a_idx"][0]]
                b = params[layout["comm_b_idx"][0]]
                use_P1 = (ell % 2 == 0)  # layer indexing 0-based: ℓ=0 -> P1
                if use_P1:
                    P_comm = self.P_comm_1
                    A_norm = self.A_norm_P1
                    Bw_norm = self.Bw_norm_P1
                else:
                    P_comm = self.P_comm_2
                    A_norm = self.A_norm_P2
                    Bw_norm = self.Bw_norm_P2

                if A_norm <= 0:
                    A_norm = 1.0
                if Bw_norm <= 0:
                    Bw_norm = 1.0

                # exp(i a Â) with Â normalization; each term c=1/4 for four ZZ per (p,q)
                # For IsingZZ: exp(-i phi/2 ZZ) equals desired i*c*a/A_norm -> phi = -2*(a/A_norm)*c
                iter_comm_A = P_comm if not orient_reverse else list(reversed(P_comm))
                for (p, q) in iter_comm_A:
                    a_p, b_p = self.alpha(p), self.beta(p)
                    a_q, b_q = self.alpha(q), self.beta(q)
                    phi_term = -2.0 * (a / A_norm) * 0.25
                    qml.IsingZZ(phi=phi_term, wires=[a_p, a_q])
                    qml.IsingZZ(phi=phi_term, wires=[a_p, b_q])
                    qml.IsingZZ(phi=phi_term, wires=[b_p, a_q])
                    qml.IsingZZ(phi=phi_term, wires=[b_p, b_q])

                # exp(i b B̂w): per (p,q), per spin, IsingXY with phi = 2*(b/Bw_norm)*w_d
                iter_comm_B = P_comm if not orient_reverse else list(reversed(P_comm))
                for (p, q) in iter_comm_B:
                    w = float(self.wd_map[(p, q)])
                    theta = (b / Bw_norm) * w
                    a_p, b_p = self.alpha(p), self.beta(p)
                    a_q, b_q = self.alpha(q), self.beta(q)
                    qml.IsingXY(phi=2.0 * theta, wires=[a_p, a_q])
                    qml.IsingXY(phi=2.0 * theta, wires=[b_p, b_q])

                # exp(-i a Â): reverse sign -> phi = +2*(a/A_norm)*c
                iter_comm_Am = list(reversed(P_comm)) if not orient_reverse else P_comm
                for (p, q) in iter_comm_Am:
                    a_p, b_p = self.alpha(p), self.beta(p)
                    a_q, b_q = self.alpha(q), self.beta(q)
                    phi_term = +2.0 * (a / A_norm) * 0.25
                    qml.IsingZZ(phi=phi_term, wires=[a_p, a_q])
                    qml.IsingZZ(phi=phi_term, wires=[a_p, b_q])
                    qml.IsingZZ(phi=phi_term, wires=[b_p, a_q])
                    qml.IsingZZ(phi=phi_term, wires=[b_p, b_q])

            # 4) Orthonormalized XY_A with zero-mean bias
            xyA_slice = layout["xyA_slice"]
            gamma_xyA = params[xyA_slice[0] : xyA_slice[1]]
            if self.n_pairs > 0:
                thetaA = self.Q_xyA @ gamma_xyA
            else:
                thetaA = qml.numpy.zeros((self.n_pairs,))

            for idx in pair_indices:
                p, q = self.pairs_spatial[idx]
                a_p, b_p = self.alpha(p), self.beta(p)
                a_q, b_q = self.alpha(q), self.beta(q)
                th = thetaA[idx]
                qml.IsingXY(phi=2.0 * th, wires=[a_p, a_q])
                qml.IsingXY(phi=2.0 * th, wires=[b_p, b_q])

            # 5) Feature-binned XY_B
            xyB_slice = layout["xyB_slice"]
            beta_B = params[xyB_slice[0] : xyB_slice[1]]
            if self.n_pairs > 0:
                thetaB = self.Psi_XYB @ beta_B
            else:
                thetaB = qml.numpy.zeros((self.n_pairs,))

            for idx in pair_indices:
                p, q = self.pairs_spatial[idx]
                a_p, b_p = self.alpha(p), self.beta(p)
                a_q, b_q = self.alpha(q), self.beta(q)
                th = thetaB[idx]
                qml.IsingXY(phi=2.0 * th, wires=[a_p, a_q])
                qml.IsingXY(phi=2.0 * th, wires=[b_p, b_q])

    # -------------------- Internal helpers --------------------
    def _build_W_xy_features(self) -> qml.numpy.ndarray:
        # Basic W columns from distances and energy differences; robust and size-independent
        if self.n_pairs == 0:
            return qml.numpy.zeros((0, 1), requires_grad=False)
        d = self.dists
        dmax = max(1e-9, self.dist_max)
        dE_list = []
        for (p, q) in self.pairs_spatial:
            dE_list.append(abs(float(self.orb_energies[q] - self.orb_energies[p])))
        dE = qml.numpy.array(dE_list, requires_grad=False)
        dEmax = max(1e-9, float(qml.numpy.max(dE)))
        # Columns
        col0 = qml.numpy.ones_like(d)
        col1 = qml.numpy.exp(-d)
        col2 = d / dmax
        col3 = qml.numpy.exp(-dE)
        col4 = (d / dmax) * qml.numpy.exp(-d)
        cols = qml.numpy.stack([col0, col1, col2, col3, col4], axis=1)
        return cols

    def _build_bias_diff(self) -> qml.numpy.ndarray:
        # Zero-mean short/long bias around median distance
        if self.n_pairs == 0:
            return qml.numpy.zeros((0, 1), requires_grad=False)
        d = self.dists
        dstar = self.dist_med
        short_mask = d < dstar
        n_short = int(qml.numpy.sum(short_mask))
        n_long = int(self.n_pairs - n_short)
        n_tot = max(1, self.n_pairs)
        w_short = (n_long / n_tot)
        w_long = -(n_short / n_tot)
        B = qml.numpy.where(short_mask, w_short, w_long)
        return qml.numpy.reshape(B, (self.n_pairs, 1))

    def _select_geminal_rank(self, max_rank_geminal: Optional[int]) -> int:
        if self.n_spatial <= 1:
            return 0
        # proxy kernel K[p,q]=1/(1+|p-q|)
        K = qml.numpy.zeros((self.n_spatial, self.n_spatial), requires_grad=False)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                K[p, q] = 1.0 / (1.0 + abs(p - q))
        w, _ = qml.numpy.linalg.eigh(K)
        w = qml.numpy.flip(qml.numpy.sort(qml.numpy.real(w)))
        total = float(qml.numpy.sum(w))
        if total <= 0:
            return 1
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
        if self.n_pairs == 0:
            return 0, qml.numpy.zeros((0, 1), requires_grad=False)
        W = W_cols
        U, S, VT = qml.numpy.linalg.svd(W, full_matrices=False)
        svals = qml.numpy.real(S)
        total = float(qml.numpy.sum(svals ** 2))
        if self.n_spatial >= 10:
            target_frac, cap = 0.99, 6
        else:
            target_frac, cap = 0.95, 4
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
        WR = W[:, :R]
        Qw, _ = qml.numpy.linalg.qr(WR)
        b = qml.numpy.squeeze(B_bias)
        for j in range(Qw.shape[1]):
            proj = float(qml.numpy.dot(Qw[:, j], b))
            b = b - proj * Qw[:, j]
        nb = float(qml.numpy.linalg.norm(b))
        if nb < 1e-10:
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
        if self.n_pairs == 0:
            return (
                qml.numpy.zeros((0, B), requires_grad=False),
                qml.numpy.zeros((0, B), requires_grad=False),
            )
        d = self.dists
        dmax = max(1e-9, self.dist_max)
        d_norm = d / dmax
        dE_list = []
        for (p, q) in self.pairs_spatial:
            dE_list.append(abs(float(self.orb_energies[q] - self.orb_energies[p])))
        dE = qml.numpy.array(dE_list, requires_grad=False)
        dEmax = max(1e-9, float(qml.numpy.max(dE)))
        e_norm = dE / dEmax

        cols: List[qml.numpy.ndarray] = []
        cols.append(qml.numpy.ones_like(d))
        if B >= 2:
            cols.append(qml.numpy.exp(-d))
        if B >= 3:
            cols.append(d_norm)
        if B >= 4:
            cols.append(qml.numpy.exp(-dE))
        if B >= 5:
            cols.append(d_norm * qml.numpy.exp(-d))
        if B >= 6:
            cols.append(e_norm)
        Phi = qml.numpy.stack(cols[:B], axis=1)
        return qml.numpy.array(Phi, requires_grad=False), qml.numpy.array(Phi, requires_grad=False)

    def _build_XYB_features(self, M: int) -> qml.numpy.ndarray:
        if self.n_pairs == 0:
            return qml.numpy.zeros((0, M), requires_grad=False)
        # RBF-like features centered along distance grid
        d = self.dists
        dmax = max(1.0, self.dist_max)
        centers = qml.numpy.linspace(0.5, dmax - 0.5, num=max(1, M), requires_grad=False)
        width = max(1.0, self.dist_med) / 1.5
        feats = []
        for m in range(M):
            c = float(centers[m]) if m < len(centers) else float(self.dist_med)
            feats.append(qml.numpy.exp(-((d - c) ** 2) / (2.0 * width ** 2)))
        Psi = qml.numpy.stack(feats[:M], axis=1)
        return qml.numpy.array(Psi, requires_grad=False)

    def _build_commutator_specs_and_norms(
        self,
    ) -> Tuple[
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        Dict[Tuple[int, int], float],
        float,
        float,
        float,
        float,
    ]:
        # Two disjoint matchings on a 1D chain
        P1: List[Tuple[int, int]] = []
        P2: List[Tuple[int, int]] = []
        for p in range(0, self.n_spatial - 1, 2):
            P1.append((p, p + 1))
        for p in range(1, self.n_spatial - 1, 2):
            P2.append((p, p + 1))
        # distance weights
        wd: Dict[Tuple[int, int], float] = {}
        for (p, q) in set(P1 + P2):
            dist = abs(p - q)
            wd[(p, q)] = math.exp(self.lambda_d * (dist - self.dist_med))
        # Frobenius norms including dimension factor sqrt(2^n)
        dim_factor = math.sqrt(float(2 ** self.n_qubits))
        # A: 4 ZZ terms per pair with coefficient 1/4
        def norm_A(P: List[Tuple[int, int]]) -> float:
            m = len(P)
            s_no_dim = math.sqrt(max(0.0, m / 4.0))  # sqrt(m)/2
            return dim_factor * s_no_dim

        # B_w: per pair sum over spins of w*(XX+YY)/2 -> 2 spins, but XX/YY terms orthogonal
        def norm_B(P: List[Tuple[int, int]]) -> float:
            ssum = 0.0
            for (p, q) in P:
                w = wd[(p, q)]
                ssum += w * w
            s_no_dim = math.sqrt(max(0.0, ssum))
            return dim_factor * s_no_dim

        return P1, P2, wd, norm_A(P1), norm_B(P1), norm_A(P2), norm_B(P2)

    def _compute_geminal_modes(self, Rg: int) -> qml.numpy.ndarray:
        if Rg <= 0 or self.n_spatial <= 0:
            return qml.numpy.zeros((self.n_spatial, 0), requires_grad=False)
        K = qml.numpy.zeros((self.n_spatial, self.n_spatial), requires_grad=False)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                K[p, q] = 1.0 / (1.0 + abs(p - q))
        w, V = qml.numpy.linalg.eigh(K)
        idx = qml.numpy.argsort(qml.numpy.real(w))[::-1]
        V = qml.numpy.real(V[:, idx])
        U_modes = V[:, :Rg]
        for k in range(U_modes.shape[1]):
            norm = float(qml.numpy.linalg.norm(U_modes[:, k]))
            if norm > 1e-12:
                U_modes[:, k] = U_modes[:, k] / norm
        return qml.numpy.array(U_modes, requires_grad=False)
