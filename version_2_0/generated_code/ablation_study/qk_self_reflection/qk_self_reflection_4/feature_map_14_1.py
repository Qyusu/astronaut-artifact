import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List


class CWHIP_ZYZ_C4_BrickMAD_AutoValidated(BaseFeatureMap):
    """C‑WHIP‑ZYZ‑C4‑BrickMAD (Per‑Channel Dictionaries, MAD‑Calibrated, Brickwork XY) — AutoValidated

    Deterministic, non-trainable feature map with:
    - Z-Y-Z single-qubit encoding from linear projections
    - Brickwork XY-style entanglers via IsingXX+IsingYY with symmetric Z wrappers
    - Row-orthonormalized per-channel dictionaries (DCT/DST variants) and chirp schedules
    - Robust winsorized MAD scaling and angle caps

    The design is qubit-count independent; default parameters suit a 10-qubit noiseless simulator.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of brickwork layers. Defaults to 2.
        theta_cap (float, optional): hard cap for any angle magnitude [rad]. Defaults to np.pi/4.
        auto_validate (bool, optional): perform deterministic candidate selection at first use.
            Defaults to True.
        seed (int, optional): seed for deterministic construction. Defaults to 7.

    Notes:
        - Input x is assumed 80-D in [0,1].
        - No measurements are included; this class only prepares the feature state.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        theta_cap: float = np.pi / 4,
        auto_validate: bool = True,
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.theta_cap: float = float(theta_cap)
        self.auto_validate: bool = bool(auto_validate)
        self.seed: int = int(seed)

        # data/model constants
        self.n_features: int = 80
        self._eps: float = 1e-8
        self._q_low: float = 0.01
        self._q_high: float = 0.99
        self._rng = np.random.default_rng(self.seed)

        # robust stats (defaults for [0,1] data)
        self._median: np.ndarray = np.full(self.n_features, 0.5, dtype=float)
        self._mad: np.ndarray = np.full(self.n_features, 0.25, dtype=float)

        # linear projection matrices per channel (rows per qubit)
        self._U_z1: Optional[np.ndarray] = None
        self._U_y: Optional[np.ndarray] = None
        self._U_z2: Optional[np.ndarray] = None
        self._U_beta: Optional[np.ndarray] = None
        self._U_theta: Optional[np.ndarray] = None

        # per-channel linear scaling coefficients
        self._c_z1: Optional[float] = None
        self._c_y: Optional[float] = None
        self._c_z2: Optional[float] = None
        self._c_beta: Optional[float] = None
        self._c_theta: Optional[float] = None

        # candidate diagnostics (deterministic selection)
        self._selected_candidate: Optional[dict] = None

    # ------------- public API: optional calibration helpers -------------
    def calibrate_stats(self, X: np.ndarray) -> None:
        """Calibrate robust per-feature median and MAD from a dataset.

        Args:
            X (np.ndarray): shape (n_samples, 80), values in [0,1].
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X must have shape (n_samples, {self.n_features}).")
        # winsorize per feature
        ql = np.quantile(X, self._q_low, axis=0)
        qh = np.quantile(X, self._q_high, axis=0)
        Xw = np.clip(X, ql, qh)
        med = np.median(Xw, axis=0)
        mad = np.median(np.abs(Xw - med), axis=0)
        mad = np.where(mad < 1e-6, 0.25, mad)  # deterministic fallback
        self._median = med.astype(float)
        self._mad = mad.astype(float)

        # re-derive per-channel coefficients against a simple quantile heuristic
        self._set_default_channel_scales()

    # ------------- feature map (quantum circuit) -------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure internal structures exist
        self._ensure_ready()

        # preprocess input (winsorized MAD, centered & scaled)
        x_tilde = self._preprocess_x(x)

        # compute per-qubit angles (linear, capped)
        z1 = self._angle_from_channel(self._U_z1, self._c_z1, x_tilde)
        y = self._angle_from_channel(self._U_y, self._c_y, x_tilde)
        z2 = self._angle_from_channel(self._U_z2, self._c_z2, x_tilde)
        beta = self._angle_from_channel(self._U_beta, self._c_beta, x_tilde)
        dth = self._angle_from_channel(self._U_theta, self._c_theta, x_tilde)

        wires = list(range(self.n_qubits))
        # layered ZYZ + brickwork XY with symmetric Z wrappers
        for layer in range(self.depth):
            # single-qubit ZYZ
            for q in wires:
                qml.RZ(phi=float(z1[q]), wires=q)
                qml.RY(phi=float(y[q]), wires=q)
                qml.RZ(phi=float(z2[q]), wires=q)

            # brickwork pairs
            start = 0 if (layer % 2 == 0) else 1
            for i in range(start, self.n_qubits - 1, 2):
                j = i + 1
                # symmetric half-angle Z wrappers with beta
                bij = float(beta[i] - beta[j])  # antisymmetric edge phase
                # entangler angle around XY generated via XX+YY
                delta_ij = 0.5 * float(dth[i] + dth[j])
                theta_ent = (np.pi / 4.0) + delta_ij
                ent_angle = 2.0 * theta_ent  # implement XY(-2*theta_ent) via XX+YY with sign

                # pre-wrapper
                qml.RZ(phi=+0.5 * bij, wires=i)
                qml.RZ(phi=-0.5 * bij, wires=j)
                # XY via IsingXX and IsingYY (negative sign per spec)
                qml.IsingXX(phi=-ent_angle, wires=[i, j])
                qml.IsingYY(phi=-ent_angle, wires=[i, j])
                # post-wrapper
                qml.RZ(phi=-0.5 * bij, wires=i)
                qml.RZ(phi=+0.5 * bij, wires=j)

    # ------------- internal: preprocessing and angles -------------
    def _preprocess_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(f"x must have shape ({self.n_features},), got {x.shape}.")
        # winsorize, center, MAD-scale
        xw = np.clip(x, self._q_low, self._q_high)
        xc = xw - self._median
        xs = xc / (self._mad + self._eps)
        return xs

    def _angle_from_channel(self, U: np.ndarray, c: float, x_tilde: np.ndarray) -> np.ndarray:
        v = U @ x_tilde  # linear projection per qubit
        a = (2.0 * np.pi * c) * v
        # hard cap
        cap = float(self.theta_cap)
        a = np.clip(a, -cap, +cap)
        return a

    # ------------- internal: readiness (candidate selection, dictionaries) -------------
    def _ensure_ready(self) -> None:
        if self._U_z1 is None:
            self._auto_build_dictionaries()
            self._set_default_channel_scales()

    def _set_default_channel_scales(self) -> None:
        # Heuristic based on |u^T x_tilde| 95%-quantile ~ q_est.
        q_est = 2.2  # conservative for MAD-scaled features
        base_c = self.theta_cap / (2.0 * np.pi * q_est)
        self._c_z1 = 0.95 * base_c
        self._c_y = 1.15 * base_c
        self._c_z2 = 0.95 * base_c
        self._c_beta = 0.80 * base_c
        self._c_theta = 0.35 * base_c

    def _auto_build_dictionaries(self) -> None:
        # Build candidate bases and chirps
        N = self.n_features
        bases = {
            "dct2": self._dct2(N),
            "dst4": self._dst4(N),
            "dct3": self._dct3(N),
        }
        chirps = {
            "alt": self._chirp_alt(N),
            "blk8": self._chirp_block(N, block=8),
            "qr79": self._chirp_quadratic_residue(N, p=79),
            "half": self._chirp_half(N),
        }
        offsets = [(1, 3), (3, 7)]  # (local, ent) small coprime strides

        # Candidate pool (<= 32): choose per-channel dictionary, chirp, and offsets
        cand_specs = []
        for d_loc in ("dct2", "dst4"):
            for d_ent in ("dct3", "dct2"):
                for ch in ("alt", "blk8", "qr79", "half"):
                    for ofs in offsets:
                        cand_specs.append((d_loc, d_ent, ch, ofs))

        best = None
        best_mu = np.inf
        for (d_loc, d_ent, ch, (of_l, of_e)) in cand_specs:
            B_loc = bases[d_loc] @ np.diag(chirps[ch])
            B_ent = bases[d_ent] @ np.diag(chirps[ch])
            Uloc_a, Uloc_b, Uloc_c = self._package_three_channels(B_loc, of_l)
            Uent_a, Uent_b = self._package_two_channels(B_ent, of_e)
            # Orthogonalize rows for numerical stability
            Uloc_a = self._row_orthonormalize(Uloc_a)
            Uloc_b = self._row_orthonormalize(Uloc_b)
            Uloc_c = self._row_orthonormalize(Uloc_c)
            Uent_a = self._row_orthonormalize(Uent_a)
            Uent_b = self._row_orthonormalize(Uent_b)
            # Mutual coherence across all channel rows
            Uall = np.vstack([Uloc_a, Uloc_b, Uloc_c, Uent_a, Uent_b])
            mu = self._mutual_coherence(Uall)
            if mu < best_mu:
                best_mu = mu
                best = {
                    "U_z1": Uloc_a,
                    "U_y": Uloc_b,
                    "U_z2": Uloc_c,
                    "U_beta": Uent_a,
                    "U_theta": Uent_b,
                    "spec": (d_loc, d_ent, ch, of_l, of_e),
                    "mu": mu,
                }

        assert best is not None
        self._U_z1 = best["U_z1"].astype(float)
        self._U_y = best["U_y"].astype(float)
        self._U_z2 = best["U_z2"].astype(float)
        self._U_beta = best["U_beta"].astype(float)
        self._U_theta = best["U_theta"].astype(float)
        self._selected_candidate = best

    # ------------- internal: packaging helpers -------------
    def _package_three_channels(self, B: np.ndarray, stride: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Select rows with three phase-shifted starts for diversity
        A = self._select_rows_periodic(B, self.n_qubits, start=0, stride=stride)
        B1 = self._select_rows_periodic(B, self.n_qubits, start=1, stride=stride)
        C = self._select_rows_periodic(B, self.n_qubits, start=2, stride=stride)
        return A, B1, C

    def _package_two_channels(self, B: np.ndarray, stride: int) -> Tuple[np.ndarray, np.ndarray]:
        A = self._select_rows_periodic(B, self.n_qubits, start=0, stride=stride)
        B1 = self._select_rows_periodic(B, self.n_qubits, start=1, stride=stride)
        return A, B1

    def _select_rows_periodic(self, B: np.ndarray, n_rows: int, start: int, stride: int) -> np.ndarray:
        N = B.shape[0]
        idx = [(start + k * stride) % N for k in range(n_rows)]
        M = B[idx, :]
        return M

    # ------------- internal: orthonormalization & metrics -------------
    def _row_orthonormalize(self, M: np.ndarray) -> np.ndarray:
        # Orthonormalize rows via QR on transpose; deterministic sign fix
        Q, R = np.linalg.qr(M.T)
        U = Q.T
        # fix row sign to make first non-zero entry positive (deterministic)
        for i in range(U.shape[0]):
            row = U[i]
            nz = np.flatnonzero(np.abs(row) > 1e-12)
            if nz.size > 0 and row[nz[0]] < 0:
                U[i] = -row
        return U

    def _mutual_coherence(self, U: np.ndarray) -> float:
        # rows assumed unit norm; compute max |<u_i,u_j>|, i!=j
        G = U @ U.T
        np.fill_diagonal(G, 0.0)
        return float(np.max(np.abs(G)))

    # ------------- internal: bases and chirps -------------
    def _dct2(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi / N * (n + 0.5) * k)
        M[0, :] *= np.sqrt(1.0 / N)
        M[1:, :] *= np.sqrt(2.0 / N)
        return M

    def _dct3(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi / N * (k + 0.5) * (n + 1.0))
        M *= np.sqrt(2.0 / N)
        M[0, :] *= np.sqrt(0.5)
        return M

    def _dst4(self, N: int) -> np.ndarray:
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.sin(np.pi / N * (n + 0.5) * (k + 0.5))
        M *= np.sqrt(2.0 / N)
        return M

    def _chirp_alt(self, N: int) -> np.ndarray:
        return np.array([1 if (i % 2 == 0) else -1 for i in range(N)], dtype=float)

    def _chirp_block(self, N: int, block: int = 8) -> np.ndarray:
        s = np.ones(N, dtype=float)
        sign = 1.0
        for i in range(0, N, block):
            s[i : i + block] = sign
            sign *= -1.0
        return s

    def _chirp_quadratic_residue(self, N: int, p: int = 79) -> np.ndarray:
        # Legendre-like +/- pattern modulo prime p; periodic extension
        s = np.ones(N, dtype=float)
        # quadratic residues mod p
        qr = set([(k * k) % p for k in range(1, p)])
        for i in range(N):
            m = i % p
            s[i] = 1.0 if (m in qr or m == 0) else -1.0
        return s

    def _chirp_half(self, N: int) -> np.ndarray:
        s = np.ones(N, dtype=float)
        s[N // 2 :] = -1.0
        return s
