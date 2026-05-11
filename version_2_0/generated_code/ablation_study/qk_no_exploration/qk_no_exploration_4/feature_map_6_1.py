import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, Dict, List, Tuple
import pennylane as qml


class PRPLNDBkMCZZVAPFeatureMap(BaseFeatureMap):
    """Per-Row Calibrated PLN-DB-kMCZZ with Variance-Aware Caps & Exact Projection (PR-PLN-DB-kMCZZ-VAP).

    Implements a scalable, device-agnostic data-encoding feature map with:
      - Alternating non-commuting single-qubit channels (RZ/RY) with linear, non-trainable angles.
      - k-sparse (k=2) data-dependent ZZ interactions on edge-colored matchings.
      - Variance-aware per-row probabilistic caps (Bernstein/Hoeffding/bootstrap) with Bonferroni control.
      - Exact Euclidean projection of scales onto an L2 sphere under box constraints.
      - Parallel round-robin mapping of 80 logical features onto n_qubits physical wires across layers.

    The design is independent of the number of qubits and adapts dynamically.

    Args:
        n_qubits (int): number of qubits
        reps (int, optional): number of repetitions of the logical block. Defaults to 1.
        delta_total (float, optional): global failure probability for multiple comparisons. Defaults to 0.05.
        X_hold (Optional[np.ndarray], optional): calibration dataset of shape (N, 80) with values in [0, 1]. Defaults to None.
        sq_budget_scale (float, optional): per-row L2 budget scale for single-qubit channels S_SQ = scale * m_rows. Defaults to 0.0225.
        zz_budget_scale (float, optional): per-edge L2 budget scale for ZZ channels S_ZZ = scale * m_edges. Defaults to 0.01.
        alpha_min (float, optional): lower box bound for single-qubit scales. Defaults to 0.02.
        alpha_max (float, optional): upper box bound for single-qubit scales. Defaults to 0.5.
        beta_min (float, optional): lower box bound for ZZ scales. Defaults to 0.01.
        beta_max (float, optional): upper box bound for ZZ scales. Defaults to 0.5.
        bootstrap_B (int, optional): number of bootstrap resamples for empirical quantile UCB. Defaults to 400.
        bootstrap_conf (float, optional): bootstrap upper confidence level in (0,1). Defaults to 0.95.
        rng_seed (int, optional): random seed for bootstrap. Defaults to 12345.

    Notes:
        - Input sample x must be shape (80,), each value in [0.0, 1.0]. Internally centered to x' = x - 0.5.
        - No trainable parameters; all angles are deterministic given the calibration inputs and hyperparameters.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 1,
        delta_total: float = 0.05,
        X_hold: Optional[np.ndarray] = None,
        sq_budget_scale: float = 0.0225,
        zz_budget_scale: float = 0.01,
        alpha_min: float = 0.02,
        alpha_max: float = 0.5,
        beta_min: float = 0.01,
        beta_max: float = 0.5,
        bootstrap_B: int = 400,
        bootstrap_conf: float = 0.95,
        rng_seed: int = 12345,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = max(1, int(reps))
        self.delta_total: float = float(delta_total)
        self.sq_budget_scale: float = float(sq_budget_scale)
        self.zz_budget_scale: float = float(zz_budget_scale)
        self.alpha_min: float = float(alpha_min)
        self.alpha_max: float = float(alpha_max)
        self.beta_min: float = float(beta_min)
        self.beta_max: float = float(beta_max)
        self.bootstrap_B: int = int(bootstrap_B)
        self.bootstrap_conf: float = float(bootstrap_conf)
        self.rng_seed: int = int(rng_seed)

        # calibration dataset (optional)
        if X_hold is not None:
            X_hold = np.asarray(X_hold, dtype=float)
            if X_hold.ndim != 2 or X_hold.shape[1] != 80:
                raise ValueError("X_hold must have shape (N, 80)")
        self.X_hold: Optional[np.ndarray] = X_hold

        # logical constants
        self.n_features: int = 80
        self.L0: int = int(math.ceil(self.n_features / self.n_qubits))

        # fixed unitary parameters (IQP sandwich)
        self._phi_cycle: Tuple[float, float] = (
            math.pi * (math.sqrt(2.0) - 1.0),
            0.5 * math.pi * (math.sqrt(3.0) - 1.0),
        )
        self._gamma_cycle: Tuple[float, float] = (math.pi / 2.0, 3.0 * math.pi / 5.0)

        # internal caches
        self._calibrated: bool = False
        self._rows: List[Dict] = []  # list of {layer, wire, feat_idx, channel}
        self._edges: List[Dict] = []  # list of {layer, wires:(i,j), feats:(fi,fj)}
        self._alpha_vec: Optional[np.ndarray] = None  # projected alphas (per row)
        self._beta_vec: Optional[np.ndarray] = None   # projected betas (per edge)
        self._row_index_map: List[Tuple[int, int, str]] = []  # (layer, wire, channel)
        self._edge_index_map: List[Tuple[int, Tuple[int, int]]] = []  # (layer, (i,j))
        self._diag: Dict[str, Dict] = {}

    # ----------------------------- Utilities -----------------------------
    def _build_mapping(self) -> None:
        """Build layer-wire-feature mapping for rows and edge matchings for ZZ."""
        self._rows = []
        self._edges = []
        self._row_index_map = []
        self._edge_index_map = []

        # rows: one-hot r vectors map feature index idx = l*n_qubits + w
        for l in range(self.L0):
            base = l * self.n_qubits
            for w in range(self.n_qubits):
                idx = base + w
                if idx < self.n_features:
                    # two channels per row: Z and Y
                    self._rows.append({"layer": l, "wire": w, "feat_idx": idx, "channel": "Z"})
                    self._rows.append({"layer": l, "wire": w, "feat_idx": idx, "channel": "Y"})
                    self._row_index_map.append((l, w, "Z"))
                    self._row_index_map.append((l, w, "Y"))

        # edges: edge-colored matching with offset = l % 2, pairs (o+2k, o+2k+1)
        for l in range(self.L0):
            offset = l % 2
            for k in range(self.n_qubits // 2):
                i = (offset + 2 * k) % self.n_qubits
                j = (offset + 2 * k + 1) % self.n_qubits
                fi = l * self.n_qubits + i
                fj = l * self.n_qubits + j
                if (fi < self.n_features) and (fj < self.n_features):
                    self._edges.append({"layer": l, "wires": (i, j), "feats": (fi, fj)})
                    self._edge_index_map.append((l, (i, j)))

    @staticmethod
    def _bernstein_alpha(B: float, var_est: float, delta_row: float) -> float:
        """Return alpha_prob from the closed-form inversion of Bernstein bound.

        Solves for t >= 0: 2*exp( - t^2 / (2 var + (2/3) B t) ) = delta_row.
        Then alpha = 1 / (2 t).
        """
        c = max(1e-16, math.log(2.0 / max(1e-16, float(delta_row))))
        # Quadratic: t^2 - (2/3) c B t - 2 c var = 0 -> positive root
        a = 1.0
        b = -(2.0 / 3.0) * c * B
        cc = -2.0 * c * max(var_est, 0.0)
        disc = max(0.0, b * b - 4.0 * a * cc)
        t = 0.5 * ((-b) + math.sqrt(disc))
        t = max(t, 1e-12)
        return 1.0 / (2.0 * t)

    @staticmethod
    def _hoeffding_alpha(sum_r2: float, delta_row: float) -> float:
        t = math.sqrt(0.5 * max(1e-16, sum_r2) * max(1e-16, math.log(2.0 / max(1e-16, float(delta_row)))))
        t = max(t, 1e-12)
        return 1.0 / (2.0 * t)

    def _empirical_quantile_ucb(self, dots: np.ndarray, delta_row: float) -> Optional[float]:
        """Upper confidence bound for the (1 - delta_row/2) quantile of |dot| using bootstrap.
        Returns alpha = 1/(2 q_UCB). If not enough data, returns None.
        """
        if dots is None or dots.size < 10:
            return None
        abs_vals = np.abs(dots)
        q = np.quantile(abs_vals, 1.0 - 0.5 * float(delta_row))
        # bootstrap UCB
        rng = np.random.default_rng(self.rng_seed)
        B = max(50, int(self.bootstrap_B))
        qs = np.empty(B, dtype=float)
        n = abs_vals.size
        for b in range(B):
            idx = rng.integers(0, n, size=n)
            qs[b] = np.quantile(abs_vals[idx], 1.0 - 0.5 * float(delta_row))
        q_ucb = float(np.quantile(qs, self.bootstrap_conf))
        if q_ucb <= 1e-12:
            return None
        return 1.0 / (2.0 * q_ucb)

    @staticmethod
    def _project_to_sphere_with_box(
        v: np.ndarray,
        S: float,
        a_min: float,
        a_max: float,
        tol: float = 1e-9,
        max_iter: int = 200,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Project v onto {alpha: sum alpha^2 = S, a_min <= alpha_i <= a_max} using bisection.
        Returns (alpha, diagnostics).
        """
        v = np.asarray(v, dtype=float)
        m = v.size
        v_clip = np.clip(v, a_min, a_max)

        # Feasibility adjustments
        S_min = m * (a_min ** 2)
        S_max = m * (a_max ** 2)
        S_adj = float(np.clip(S, S_min + 1e-12, S_max - 1e-12))

        norm2 = float(np.sum(v_clip * v_clip))
        if abs(norm2 - S_adj) <= tol:
            return v_clip, {
                "mu": 0.0,
                "norm2_in": norm2,
                "norm2_out": norm2,
                "iters": 0,
            }

        def f(mu: float) -> float:
            z = v_clip / (1.0 + mu)
            z = np.clip(z, a_min, a_max)
            return float(np.sum(z * z) - S_adj)

        # Bracket: f is strictly decreasing in mu. Aim for f(mu_low) > 0 > f(mu_high).
        mu_low = -0.999999
        f_low = f(mu_low)
        mu_high = 1.0
        f_high = f(mu_high)
        iters = 0
        # Increase mu_high until f_high <= 0
        while f_high > 0.0 and iters < max_iter:
            mu_high *= 2.0
            f_high = f(mu_high)
            iters += 1

        # If still no bracket, fall back to clipping extremes
        if f_low < 0.0 and f_high < 0.0:
            z = np.clip(v_clip / (1.0 + mu_high), a_min, a_max)
            return z, {"mu": mu_high, "norm2_in": norm2, "norm2_out": float(np.sum(z * z)), "iters": iters}

        # Bisection
        it = 0
        while it < max_iter:
            mu_mid = 0.5 * (mu_low + mu_high)
            f_mid = f(mu_mid)
            if abs(f_mid) <= tol or abs(mu_high - mu_low) <= tol:
                z = np.clip(v_clip / (1.0 + mu_mid), a_min, a_max)
                return z, {
                    "mu": mu_mid,
                    "norm2_in": norm2,
                    "norm2_out": float(np.sum(z * z)),
                    "iters": iters + it,
                }
            if f_mid > 0.0:
                mu_low = mu_mid
            else:
                mu_high = mu_mid
            it += 1
        # Final
        mu_mid = 0.5 * (mu_low + mu_high)
        z = np.clip(v_clip / (1.0 + mu_mid), a_min, a_max)
        return z, {"mu": mu_mid, "norm2_in": norm2, "norm2_out": float(np.sum(z * z)), "iters": iters + it}

    def _ensure_calibrated(self) -> None:
        if self._calibrated:
            return

        self._build_mapping()

        # counts
        m_rows = len(self._rows)
        m_edges = len(self._edges)
        m_total = m_rows + m_edges
        if m_total == 0:
            # degenerate case (should not happen for n_qubits >= 1)
            self._alpha_vec = np.array([], dtype=float)
            self._beta_vec = np.array([], dtype=float)
            self._calibrated = True
            return

        delta_row = self.delta_total / float(m_total)

        # Prepare centered calibration data if provided
        Xc = None
        if self.X_hold is not None:
            Xc = np.asarray(self.X_hold, dtype=float) - 0.5

        # Per-row tilde alpha (one-hot r)
        alpha_tilde: List[float] = []
        for row in self._rows:
            # r: one-hot on feature idx
            sum_r2 = 1.0
            l1_norm = 1.0
            B = 0.5  # max |r_p| / 2 for one-hot with |r_p| = 1
            var_est = 0.0
            dots = None
            if Xc is not None:
                dots = Xc[:, row["feat_idx"]]
                var_est = float(np.var(dots, ddof=1)) if Xc.shape[0] > 1 else 0.0
            else:
                # uniform proxy in [-0.5, 0.5]
                var_est = 1.0 / 12.0

            a_bern = self._bernstein_alpha(B=B, var_est=var_est, delta_row=delta_row)
            a_hoef = self._hoeffding_alpha(sum_r2=sum_r2, delta_row=delta_row)
            a_qub = self._empirical_quantile_ucb(dots=dots, delta_row=delta_row) if Xc is not None else None

            a_prob = a_bern if a_qub is None else min(a_bern, a_qub)
            a_prob = min(a_prob, a_hoef)
            a_hard = 1.0 / (2.0 * l1_norm)
            a_tilde = min(a_hard, a_prob)
            alpha_tilde.append(a_tilde)

        alpha_tilde = np.array(alpha_tilde, dtype=float)

        # Per-edge tilde beta (k=2 with coefficients 1/sqrt(2))
        beta_tilde: List[float] = []
        for edge in self._edges:
            sum_r2 = 1.0  # (1/sqrt(2))^2 + (1/sqrt(2))^2
            l1_norm = math.sqrt(2.0)  # |1/sqrt(2)| + |1/sqrt(2)|
            B = (1.0 / math.sqrt(2.0)) * 0.5
            var_est = 0.0
            dots = None
            if Xc is not None:
                fi, fj = edge["feats"]
                dots = (Xc[:, fi] + Xc[:, fj]) / math.sqrt(2.0)
                var_est = float(np.var(dots, ddof=1)) if Xc.shape[0] > 1 else 0.0
            else:
                var_est = 1.0 / 12.0  # proxy

            b_bern = self._bernstein_alpha(B=B, var_est=var_est, delta_row=delta_row)
            b_hoef = self._hoeffding_alpha(sum_r2=sum_r2, delta_row=delta_row)
            b_qub = self._empirical_quantile_ucb(dots=dots, delta_row=delta_row) if Xc is not None else None

            b_prob = b_bern if b_qub is None else min(b_bern, b_qub)
            b_prob = min(b_prob, b_hoef)
            b_hard = 1.0 / (2.0 * l1_norm)
            b_tilde = min(b_hard, b_prob)
            beta_tilde.append(b_tilde)

        beta_tilde = np.array(beta_tilde, dtype=float) if m_edges > 0 else np.array([], dtype=float)

        # Exact projection onto sphere with box constraints
        # Budgets scale with counts
        S_SQ = float(self.sq_budget_scale * max(1, m_rows))
        S_ZZ = float(self.zz_budget_scale * max(1, m_edges)) if m_edges > 0 else 0.0

        # Single-qubit projection
        alpha_proj, diag_a = self._project_to_sphere_with_box(
            v=alpha_tilde,
            S=S_SQ,
            a_min=self.alpha_min,
            a_max=self.alpha_max,
        )
        self._alpha_vec = alpha_proj

        # ZZ projection
        if m_edges > 0:
            beta_proj, diag_b = self._project_to_sphere_with_box(
                v=beta_tilde,
                S=S_ZZ,
                a_min=self.beta_min,
                a_max=self.beta_max,
            )
        else:
            beta_proj, diag_b = np.array([], dtype=float), {"mu": 0.0, "norm2_in": 0.0, "norm2_out": 0.0, "iters": 0}
        self._beta_vec = beta_proj

        # Diagnostics cache (optional for external inspection)
        self._diag = {
            "single_qubit": {
                "m_rows": m_rows,
                "S": S_SQ,
                "alpha_tilde_mean": float(np.mean(alpha_tilde)) if m_rows > 0 else 0.0,
                "alpha_proj_mean": float(np.mean(alpha_proj)) if m_rows > 0 else 0.0,
                "proj_diag": diag_a,
            },
            "zz": {
                "m_edges": m_edges,
                "S": S_ZZ,
                "beta_tilde_mean": float(np.mean(beta_tilde)) if m_edges > 0 else 0.0,
                "beta_proj_mean": float(np.mean(beta_proj)) if m_edges > 0 else 0.0,
                "proj_diag": diag_b,
            },
        }

        self._calibrated = True

    # --------------------------- Feature map ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PR-PLN-DB-kMCZZ-VAP feature map circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure calibration and mappings are prepared once
        self._ensure_calibrated()

        # Centered features x' in [-0.5, 0.5]
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != self.n_features:
            raise ValueError("Input x must be shape (80,)")
        xp = x - 0.5

        # Convenience: map from (layer, wire, channel)-> alpha, and (layer, (i,j))-> beta
        # _rows and _alpha_vec share order
        alpha_map: Dict[Tuple[int, int, str], float] = {}
        for idx, row in enumerate(self._rows):
            alpha_map[(row["layer"], row["wire"], row["channel"])] = float(self._alpha_vec[idx])

        beta_map: Dict[Tuple[int, Tuple[int, int]], float] = {}
        for idx, edge in enumerate(self._edges):
            beta_map[(edge["layer"], edge["wires"]) ] = float(self._beta_vec[idx])

        # H-sandwich (IQP-like)
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Parallel round-robin layers with reps
        for _rep in range(self.reps):
            for l in range(self.L0):
                # Rightmost in layer: Rx on all wires
                gamma = self._gamma_cycle[l % len(self._gamma_cycle)]
                for w in range(self.n_qubits):
                    qml.RX(phi=gamma, wires=w)

                # Data single-qubit encodings (RZ then RY)
                base = l * self.n_qubits
                for w in range(self.n_qubits):
                    idx = base + w
                    if idx < self.n_features:
                        az = alpha_map.get((l, w, "Z"), 0.0)
                        ay = alpha_map.get((l, w, "Y"), 0.0)
                        # angles: 2π * alpha * (r·x') with r one-hot -> xp[idx]
                        phi_z = 2.0 * math.pi * az * float(xp[idx])
                        phi_y = 2.0 * math.pi * ay * float(xp[idx])
                        qml.RZ(phi=phi_z, wires=w)
                        qml.RY(phi=phi_y, wires=w)

                # Data-dependent ZZ on matching edges
                for edge in self._edges:
                    if edge["layer"] != l:
                        continue
                    i, j = edge["wires"]
                    fi, fj = edge["feats"]
                    # h·x' with h = (1/sqrt(2))(e_fi + e_fj)
                    hx = (float(xp[fi]) + float(xp[fj])) / math.sqrt(2.0)
                    beta = beta_map.get((l, (i, j)), 0.0)
                    phi_zz = 2.0 * math.pi * beta * hx
                    qml.IsingZZ(phi=phi_zz, wires=(i, j))

                # Fixed ZZ ring entangler (leftmost within the layer)
                phi = self._phi_cycle[l % len(self._phi_cycle)]
                for w in range(self.n_qubits):
                    u = w
                    v = (w + 1) % self.n_qubits
                    qml.IsingZZ(phi=phi, wires=(u, v))

        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
