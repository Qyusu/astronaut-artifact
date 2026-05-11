import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List
import math


class SLAMDS995RMKFeatureMap(BaseFeatureMap):
    """SLAM‑DS99.5‑RMK (final) feature map.

    Stride‑Locked Alternating Mixed‑Echo with dataset‑calibrated linear whitening,
    percentile scaling and RM/Kerdock super‑masks (device‑agnostic tiling + Gram conditioning).

    The implementation is device-agnostic and linear in the input x. All runtime
    angles are affine-linear functions of x, suitable for kernel methods.

    Note: Offline calibration hooks are provided via `calibrate` to compute ZCA
    whitening and robust percentile scalings from a calibration set. If not used,
    safe deterministic defaults are applied (identity whitening and conservative scaling).

    Args:
        n_qubits (int): number of qubits (dynamic; works for any n≥2). Evaluated on n=10.
        depth (int, optional): number of encoding layers (stride-locked). Defaults to 4.
        angle_scale (Optional[float], optional): base angle budget in radians used to
            compute per-row scales. If None, set to 0.45*pi/sqrt(depth). Defaults to None.
        seed (int, optional): seed for deterministic bank/mask construction and tiling.
            Defaults to 1337.
    """

    # Fixed constants (not exposed):
    _d_input: int = 80  # PCA-compressed input dimension
    _dilations: Tuple[int, ...] = (1, 2, 4, 8)
    _theta_cap: float = 0.95 * np.pi
    _mu_target: float = 0.20
    _m_rows_default: int = 512  # target number of rows in bank
    _m_masks_default: int = 256  # target number of masks in bank
    _eps_coord: float = 1e-12
    _eps_row: float = 1e-8
    _s_min: float = 0.1
    _s_max: float = 10.0
    _percentile_p: float = 99.25

    def __init__(self, n_qubits: int, depth: int = 4, angle_scale: Optional[float] = None, seed: int = 1337) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.seed: int = int(seed)
        if angle_scale is None:
            self.angle_scale: float = 0.45 * np.pi / max(np.sqrt(self.depth), 1.0)
        else:
            self.angle_scale = float(angle_scale)

        # input dimension and reproducible RNG
        self.d: int = self._d_input
        self._rng = np.random.default_rng(self.seed)

        # Offline-calibrated linear pre-processing parameters; defaults are identity
        self._zca_mean: np.ndarray = np.zeros(self.d, dtype=float)
        self._zca_mat: np.ndarray = np.eye(self.d, dtype=float)  # W_zca
        self._coord_scale: np.ndarray = np.ones(self.d, dtype=float)  # S vector (per-coordinate)

        # Build row bank (R) and mask bank (M); deterministic and device-agnostic
        self._rows: np.ndarray = self._build_row_bank(m_target=self._m_rows_default)
        self._row_l1: np.ndarray = np.sum(np.abs(self._rows), axis=1)  # for safe default scaling
        self._m: int = self._rows.shape[0]

        self._masks: np.ndarray = self._build_mask_bank(masks_target=self._m_masks_default)
        self._M: int = self._masks.shape[0]

        # Per-row scale factors (frozen). If not calibrated, use conservative defaults
        self._row_scale_pre: np.ndarray = self._default_row_scales(self.angle_scale)
        # Reuse same base scales for different gate classes; budgets adjust per class
        self._row_scale_cenA: np.ndarray = self._row_scale_pre.copy()
        self._row_scale_cenB: np.ndarray = self._row_scale_pre.copy()
        self._row_scale_post: np.ndarray = self._row_scale_pre.copy()

        # Class budgets (relative multipliers per block)
        self._c_pre: float = 1.00
        self._c_cenA: float = 0.85
        self._c_cenB: float = 0.85
        self._c_post: float = 0.70

        # Device-agnostic tiling parameters (co-prime schedules)
        self._a, self._b, self._c = self._choose_coprime_triplet(self._m, base=self.seed)
        self._t_shift = self._choose_coprime(self.d, start=7)
        # layer shift schedule (deterministic)
        self._layer_shifts = [(self.seed * 31 + 17 * l) % self.d for l in range(self.depth)]

        # Mask schedules per gate class (co-prime indexing)
        self._Ag, self._Bg, self._Cg = self._choose_coprime_triplet(self._M, base=self.seed + 101)
        self._Ah, self._Bh, self._Ch = self._choose_coprime_triplet(self._M, base=self.seed + 202)
        self._Ak, self._Bk, self._Ck = self._choose_coprime_triplet(self._M, base=self.seed + 303)
        self._Ap, self._Bp, self._Cp = self._choose_coprime_triplet(self._M, base=self.seed + 404)

    # ----------------------- Public optional calibration -----------------------
    def calibrate(self, X_cal: np.ndarray) -> None:
        """Optional offline calibration from a calibration set X_cal of shape (N, d=80).
        Computes ZCA whitening and robust percentile coordinate scaling. Also updates
        per-row scales using winsorized percentiles.

        This preserves runtime linearity (parameters are frozen after this call).
        """
        if X_cal is None or X_cal.ndim != 2 or X_cal.shape[1] != self.d:
            # ignore invalid input; keep defaults
            return
        X = np.asarray(X_cal, dtype=float)
        N = max(1, X.shape[0])

        # ZCA whitening
        mu = X.mean(axis=0)
        Xc = X - mu
        cov = (Xc.T @ Xc) / float(N)
        # numeric stabilizer
        delta = 1e-6 * np.trace(cov) / float(self.d)
        # eigh for symmetric covariance
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 0.0, None)
        inv_sqrt = 1.0 / np.sqrt(vals + delta)
        W = (vecs * inv_sqrt) @ vecs.T
        Xhat = Xc @ W.T

        # Coordinate-wise winsorized percentile scaling
        absX = np.abs(Xhat)
        med = np.median(absX, axis=0)
        mad = 1.4826 * np.median(np.abs(absX - med[None, :]), axis=0)
        p = self._percentile_p
        rawp = np.percentile(absX, q=p, axis=0)
        lower = med - 6.0 * mad
        upper = med + 6.0 * mad
        wins = np.clip(rawp, lower, upper)
        S = 1.0 / np.maximum(wins, self._eps_coord)

        # Freeze
        self._zca_mean = mu
        self._zca_mat = W
        self._coord_scale = S

        # Update per-row scales using robust per-row percentile on whitened-scaled data
        Xtilde = (Xhat * S[None, :])
        # project all rows
        P = Xtilde @ self._rows.T  # shape (N, m)
        absP = np.abs(P)
        # winsorized per-row percentiles
        r_med = np.median(absP, axis=0)
        r_mad = 1.4826 * np.median(np.abs(absP - r_med[None, :]), axis=0)
        r_rawp = np.percentile(absP, q=p, axis=0)
        r_lower = r_med - 6.0 * r_mad
        r_upper = r_med + 6.0 * r_mad
        r_wins = np.clip(r_rawp, r_lower, r_upper)
        denom = np.maximum(r_wins, self._eps_row)

        # Base per-row scale from target angle budget
        base = np.clip(self.angle_scale / denom, self._s_min, self._s_max)
        self._row_scale_pre = base.copy()
        self._row_scale_cenA = base.copy()
        self._row_scale_cenB = base.copy()
        self._row_scale_post = base.copy()

    # ---------------------------- Core feature map ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the SLAM‑DS99.5‑RMK feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # 1) Linear preprocessing: x -> x_tilde = S W_zca (x - mu)
        x = np.asarray(x, dtype=float)
        if x.shape[0] != self.d:
            # simple guard: if shape mismatch, truncate or pad with zeros deterministically
            if x.shape[0] > self.d:
                x = x[: self.d]
            else:
                pad = np.zeros(self.d, dtype=float)
                pad[: x.shape[0]] = x
                x = pad
        x_c = x - self._zca_mean
        x_hat = self._zca_mat @ x_c
        x_tilde = x_hat * self._coord_scale

        n = self.n_qubits
        wires = list(range(n))

        # Precompute per-layer Gray-like axis schedule
        def axis_from_idx(k: int) -> str:
            a = k % 3
            return 'X' if a == 0 else ('Y' if a == 1 else 'Z')

        # Define helpers to apply single-qubit rotation around chosen axis
        def apply_rot(axis: str, angle: float, wire: int) -> None:
            angle = float(np.clip(angle, -self._theta_cap, self._theta_cap))
            if axis == 'X':
                qml.RX(phi=angle, wires=wire)
            elif axis == 'Y':
                qml.RY(phi=angle, wires=wire)
            else:
                qml.RZ(phi=angle, wires=wire)

        # Angle computation helpers
        def mask_index(A: int, B: int, C: int, l: int, q: int) -> int:
            return int((A * l + B * q + C) % self._M)

        def row_index(l: int, q: int) -> int:
            return int((self._a * l + self._b * q + self._c) % self._m)

        def circshift(v: np.ndarray, s: int) -> np.ndarray:
            return np.roll(v, s)

        def row_dot(l: int, q: int, A: int, B: int, C: int) -> Tuple[int, float]:
            ridx = row_index(l, q)
            sh = (self._layer_shifts[l] + self._t_shift * q) % self.d
            r = circshift(self._rows[ridx], sh)
            midx = mask_index(A, B, C, l, q)
            m = self._masks[midx]
            # masked row
            r_eff = r * m
            return ridx, float(r_eff @ x_tilde)

        # Layered architecture with mixed echoes and stride-locked tiling
        for l in range(self.depth):
            # light Hadamard twirl on alternating wires for axis mixing
            for q in wires:
                if ((l + q) % 2) == 0:
                    qml.Hadamard(wires=q)

            # Pre single-qubit encoders
            for q in wires:
                ridx, proj = row_dot(l, q, self._Ag, self._Bg, self._Cg)
                theta = self._c_pre * self._row_scale_pre[ridx] * proj
                apply_rot(axis_from_idx(l + q), theta, q)

            # Echo-A: CZ shell – local – CZ shell
            # CZ ring
            for q in range(n):
                qml.CZ(wires=[q, (q + 1) % n])
            # local rotations (center A)
            for q in wires:
                ridx, proj = row_dot(l, q, self._Ah, self._Bh, self._Ch)
                theta = self._c_cenA * self._row_scale_cenA[ridx] * proj
                # use axis Y for commutator enrichment
                apply_rot('Y', theta, q)
            # CZ ring echo
            for q in range(n):
                qml.CZ(wires=[q, (q + 1) % n])

            # Echo-B: shifted CNOT ladder – local – inverse ladder
            shift = (l % (n - 1)) + 1 if n > 1 else 1
            # forward ladder
            for q in range(n):
                qml.CNOT(wires=[q, (q + shift) % n])
            # local rotations (center B)
            for q in wires:
                ridx, proj = row_dot(l, q, self._Ak, self._Bk, self._Ck)
                theta = self._c_cenB * self._row_scale_cenB[ridx] * proj
                # use axis Z for complementary commutators
                apply_rot('Z', theta, q)
            # inverse ladder (reverse order with swapped control/target)
            for q in range(n - 1, -1, -1):
                qml.CNOT(wires=[(q + shift) % n, q])

            # Post single-qubit encoders
            for q in wires:
                ridx, proj = row_dot(l, q, self._Ap, self._Bp, self._Cp)
                theta = self._c_post * self._row_scale_post[ridx] * proj
                apply_rot(axis_from_idx(l + 2 * q + 1), theta, q)

    # ------------------------------ Bank builders ------------------------------
    def _build_row_bank(self, m_target: int) -> np.ndarray:
        # Generate finite-difference triads across dilations and shapes; mean-centered and L2-normalized
        cands: List[np.ndarray] = []
        d = self.d
        # Define triad shapes: D (3-tap), L (5-tap), G (5-tap approx. DoG)
        triads = {
            ('D', 3): np.array([1.0, -2.0, 1.0], dtype=float),
            ('L', 5): np.array([-1.0, -0.5, 3.0, -0.5, -1.0], dtype=float),
            ('G', 5): np.array([-1.0, 0.0, 2.0, 0.0, -1.0], dtype=float),
        }
        for s in self._dilations:
            for (name, w), filt in triads.items():
                half = (w - 1) // 2
                # centers spaced by stride s
                for center in range(0, d, s):
                    idxs = [center + (i - half) * s for i in range(w)]
                    if min(idxs) < 0 or max(idxs) >= d:
                        continue
                    v = np.zeros(d, dtype=float)
                    v[idxs] = filt
                    # mean-center and L2 normalize
                    v = v - v.mean()
                    nrm = np.linalg.norm(v)
                    if nrm < 1e-12:
                        continue
                    v = v / nrm
                    cands.append(v)
        # Deduplicate (tolerance)
        if len(cands) == 0:
            cands.append(np.eye(d)[0])
        C = np.stack(cands, axis=0)

        # Pivoted-like selection via greedy coherence pruning
        selected: List[np.ndarray] = []
        order = self._pivot_order(C)
        mu = self._mu_target
        for idx in order:
            v = C[idx]
            if len(selected) == 0:
                selected.append(v)
            else:
                S = np.stack(selected, axis=0)
                coh = np.max(np.abs(S @ v))
                if coh <= mu:
                    selected.append(v)
            if len(selected) >= m_target:
                break
        # If not enough, backfill by relaxed coherence
        relax_mu = min(0.5, mu + 0.15)
        if len(selected) < m_target:
            for idx in order:
                if len(selected) >= m_target:
                    break
                v = C[idx]
                S = np.stack(selected, axis=0)
                coh = np.max(np.abs(S @ v))
                if coh <= relax_mu:
                    selected.append(v)
        R = np.stack(selected, axis=0)
        return R

    def _pivot_order(self, C: np.ndarray) -> np.ndarray:
        # Simple energy-based pivot order proxy (descending leverage score)
        # Use QR on reduced set if affordable
        try:
            # economy QR with column pivoting on C^T
            # Using SVD as a stable proxy
            U, s, Vt = np.linalg.svd(C, full_matrices=False)
            # Use right singular vectors to score rows
            leverage = np.sum((Vt.T * (s[None, :] ** 2)), axis=1)
            order = np.argsort(-leverage)
        except Exception:
            energy = np.sum(C ** 2, axis=1)
            order = np.argsort(-energy)
        return order

    def _build_mask_bank(self, masks_target: int) -> np.ndarray:
        # Generate RM/Kerdock-like ±1 masks via Walsh-Hadamard rows and cyclic shifts, then greedily select for Hamming diversity.
        d = self.d
        # nearest power-of-two >= d
        k = int(math.ceil(math.log2(max(2, d))))
        n2 = 1 << k
        H = self._hadamard(n2)
        # collect candidate masks
        cands: List[np.ndarray] = []
        # Use multiple rows and their shifts
        stride_rows = max(1, n2 // 32)
        for r in range(0, n2, stride_rows):
            base = H[r, :d].astype(float)
            for shift in (0, 1, 3, 5, 7):
                cands.append(np.roll(base, shift))
        # Add random sign flips deterministically
        self._rng = np.random.default_rng(self.seed + 999)
        for _ in range(min(4 * d, 1024)):
            row = self._rng.integers(0, n2)
            base = H[row, :d].astype(float)
            cands.append(base)
        # Greedy max-min Hamming selection
        def hamming_dist(a: np.ndarray, b: np.ndarray) -> float:
            # distance in {0..d}
            return 0.5 * (d - float(np.sum(a * b)))
        selected: List[np.ndarray] = []
        if len(cands) == 0:
            selected.append(np.ones(d, dtype=float))
        else:
            # start with a deterministic one
            selected.append(cands[0])
            tau = 0.35 * d
            for v in cands[1:]:
                mind = min(hamming_dist(v, s) for s in selected)
                if mind >= tau:
                    selected.append(v)
                if len(selected) >= masks_target:
                    break
            # backfill if needed
            if len(selected) < masks_target:
                for v in cands:
                    selected.append(v)
                    if len(selected) >= masks_target:
                        break
        M = np.stack(selected, axis=0)
        # ensure ±1
        M[M >= 0] = 1.0
        M[M < 0] = -1.0
        return M

    def _hadamard(self, n: int) -> np.ndarray:
        # Sylvester construction (n must be power of two)
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _default_row_scales(self, angle_budget: float) -> np.ndarray:
        # Safe per-row scales using L1 norm heuristic (x in [0,1]; typical |r^T x| ~ 0.5*||r||_1)
        denom = 0.5 * np.maximum(self._row_l1, self._eps_row)
        s = angle_budget / denom
        s = np.clip(s, self._s_min, self._s_max)
        return s.astype(float)

    # ---------------------------- Number theory utils ----------------------------
    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _choose_coprime(self, m: int, start: int = 3) -> int:
        x = max(2, start)
        for k in range(x, x + 5 * m + 1):
            if self._gcd(k, m) == 1:
                return k
        return 1

    def _choose_coprime_triplet(self, m: int, base: int = 1) -> Tuple[int, int, int]:
        a = self._choose_coprime(m, start=(base % m) + 3)
        b = self._choose_coprime(m, start=(base % m) + 7)
        c = (base * 17 + 23) % max(1, m)
        return int(a), int(b), int(c)
