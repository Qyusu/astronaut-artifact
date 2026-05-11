import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple


class TriAxisAXDECEPEV6FeatureMap(BaseFeatureMap):
    """TriAxis‑AXDEC‑EPE v6 feature map.

    Q-agnostic logical mapping with robust normalization and corrected amplitudes.
    Implements tri-axial singles (RZ, RX, RY) and echoed-palindromic ZZ layers.

    Args:
        n_qubits (int): number of qubits (dynamic; evaluated at Q=10 typically)
        depth (int, optional): number of macro layers T (canonical 4). Defaults to 4.
        beta (float, optional): exponent for single-qubit frequency norm. Defaults to 0.85.
        mu (float, optional): exponent for ZZ frequency norm. Defaults to 0.5.
        alpha (float, optional): echo pre-factor for pre ZZ sublayer. Defaults to 0.5.
        lambda_z (float, optional): base amplitude for Z-axis singles Λ_Z. Defaults to 0.35.
        lambda_x (float, optional): base amplitude for X-axis singles Λ_X. Defaults to 0.45.
        lambda_y (float, optional): base amplitude for Y-axis singles Λ_Y. Defaults to 0.40.
        lambda_zz (float, optional): base amplitude for ZZ terms Λ_ZZ. Defaults to 0.60.
        seed_cal (int, optional): RNG seed for calibration sampling. Defaults to 2025.
        seed_C (int, optional): RNG seed to generate 80x80 orthonormal C. Defaults to 123456.
        seed_U (int, optional): RNG seed to generate 80x80 orthonormal U. Defaults to 234567.
        seed_V (int, optional): RNG seed to generate 80x80 orthonormal V. Defaults to 345678.
    """

    # fixed compressed input dimension
    D_IN: int = 80

    # canonical logical width and sublayers (S = 4)
    Q0: int = 20
    S: int = 4

    # robust scaling hyperparameters (fixed)
    W_P99: float = 0.6
    W_MAD: float = 0.4
    EPS: float = 1e-12

    # amplitude clips (fixed)
    LAMBDA_MIN: float = 0.03
    LAMBDA_MAX: float = 0.60
    GAMMA_MIN: float = 0.02
    GAMMA_MAX: float = 1.00

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        beta: float = 0.85,
        mu: float = 0.5,
        alpha: float = 0.5,
        lambda_z: float = 0.35,
        lambda_x: float = 0.45,
        lambda_y: float = 0.40,
        lambda_zz: float = 0.60,
        seed_cal: int = 2025,
        seed_C: int = 123456,
        seed_U: int = 234567,
        seed_V: int = 345678,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.beta: float = float(beta)
        self.mu: float = float(mu)
        self.alpha: float = float(alpha)
        # clip base amplitudes conservatively
        self.lambda_z: float = float(np.clip(lambda_z, self.LAMBDA_MIN, self.LAMBDA_MAX))
        self.lambda_x: float = float(np.clip(lambda_x, self.LAMBDA_MIN, self.LAMBDA_MAX))
        self.lambda_y: float = float(np.clip(lambda_y, self.LAMBDA_MIN, self.LAMBDA_MAX))
        self.lambda_zz: float = float(lambda_zz)

        # seeds
        self.seed_cal: int = int(seed_cal)
        self.seed_C: int = int(seed_C)
        self.seed_U: int = int(seed_U)
        self.seed_V: int = int(seed_V)

        # build orthonormal bases C, U, V (80x80)
        self.C: np.ndarray = self._qr_orthonormal(self.D_IN, self.seed_C)
        self.U: np.ndarray = self._qr_orthonormal(self.D_IN, self.seed_U)
        self.V: np.ndarray = self._qr_orthonormal(self.D_IN, self.seed_V)

        # frequency sets per axis and normalized maxima
        self.F_Z: np.ndarray = np.array([1.0, 3.0, 5.0, 7.0], dtype=float)
        self.F_X: np.ndarray = np.array([2.0, 11.0, 13.0, 17.0], dtype=float)
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.F_Y: np.ndarray = np.array([1.0, np.sqrt(2.0), phi, np.sqrt(3.0)], dtype=float)
        self.F_MAX: Dict[str, float] = {
            "Z": float(np.max(self.F_Z)),
            "X": float(np.max(self.F_X)),
            "Y": float(np.max(self.F_Y)),
        }

        # canonical logical index maps per basis (t,lq)->k in [0..79]
        self.idx_Z: np.ndarray
        self.idx_X: np.ndarray
        self.idx_Y: np.ndarray
        self.idx_Z, self.idx_X, self.idx_Y = self._build_logical_index_tables(self.S, self.Q0, self.D_IN)

        # calibration scales per basis using synthetic, label-agnostic pool
        self.scale_Z, self.scale_X, self.scale_Y = self._calibrate_scales()

        # ZZ coefficients (constant after standardization inside theta)
        gamma_val = float(np.clip(self.lambda_zz / 1.0, self.GAMMA_MIN, self.GAMMA_MAX))
        self.gamma_Z: float = gamma_val
        self.gamma_X: float = gamma_val
        self.gamma_Y: float = gamma_val

    # ------------------------ utils ------------------------
    def _qr_orthonormal(self, d: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(d, d))
        Q, _ = np.linalg.qr(A)
        # ensure det +1 for orientation consistency
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        return Q.astype(float)

    def _build_logical_index_tables(self, S: int, Q0: int, D: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # same mapping for Z, X, Y (basis-independent mapping)
        idx = np.zeros((S, Q0), dtype=int)
        for t in range(S):
            for lq in range(Q0):
                idx[t, lq] = (lq + Q0 * t) % D
        return idx.copy(), idx.copy(), idx.copy()

    def _p99(self, arr: np.ndarray) -> float:
        return float(np.quantile(arr, 0.99))

    def _mad(self, arr: np.ndarray) -> float:
        med = np.median(arr)
        return float(np.median(np.abs(arr - med)))

    def _calibrate_scales(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed_cal)
        N_cal = 256
        Xcal = rng.uniform(low=0.0, high=1.0, size=(N_cal, self.D_IN))
        Y = (Xcal @ self.C.T)
        Z = (Xcal @ self.U.T)
        W = (Xcal @ self.V.T)
        scale_Z = np.empty(self.D_IN, dtype=float)
        scale_X = np.empty(self.D_IN, dtype=float)
        scale_Y = np.empty(self.D_IN, dtype=float)
        for k in range(self.D_IN):
            p99_z = self._p99(np.abs(Y[:, k]))
            mad_z = self._mad(np.abs(Y[:, k]))
            p99_x = self._p99(np.abs(Z[:, k]))
            mad_x = self._mad(np.abs(Z[:, k]))
            p99_y = self._p99(np.abs(W[:, k]))
            mad_y = self._mad(np.abs(W[:, k]))
            scale_Z[k] = self.W_P99 * p99_z + self.W_MAD * mad_z + self.EPS
            scale_X[k] = self.W_P99 * p99_x + self.W_MAD * mad_x + self.EPS
            scale_Y[k] = self.W_P99 * p99_y + self.W_MAD * mad_y + self.EPS
        return scale_Z, scale_X, scale_Y

    def _freq_hat(self, basis: str, t_wrap: int) -> float:
        # frequency index per sublayer is t_wrap mod |F_B|
        if basis == "Z":
            f = float(self.F_Z[t_wrap % len(self.F_Z)])
            return f / self.F_MAX["Z"]
        if basis == "X":
            f = float(self.F_X[t_wrap % len(self.F_X)])
            return f / self.F_MAX["X"]
        # Y
        f = float(self.F_Y[t_wrap % len(self.F_Y)])
        return f / self.F_MAX["Y"]

    def _pairings(self, Q: int, t: int, echo_shift: bool = False) -> List[Tuple[int, int]]:
        # deterministic ring shift; base pairs (0,1),(2,3),... then rotate by shift
        shift = (t + (1 if echo_shift else 0)) % max(1, Q)
        order = [((i + shift) % Q) for i in range(Q)]
        pairs: List[Tuple[int, int]] = []
        i = 0
        while i + 1 < Q:
            a = order[i]
            b = order[i + 1]
            if a != b:
                pairs.append((min(a, b), max(a, b)))
            i += 2
        # remove duplicates while preserving order
        seen = set()
        out: List[Tuple[int, int]] = []
        for p in pairs:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    # ------------------------ main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float)
        assert x.ndim == 1 and x.shape[0] == self.D_IN, "x must be a 1D array of length 80"

        # linear projections per axis
        y = self.C @ x
        z = self.U @ x
        w = self.V @ x

        # standardized coordinates (unitless)
        sZ = y / self.scale_Z
        sX = z / self.scale_X
        sY = w / self.scale_Y

        Q = self.n_qubits
        if Q <= 0:
            return

        # map physical wire q -> logical lq in [0..Q0-1]
        def lq_map(q: int) -> int:
            return q % self.Q0

        for t in range(self.depth):
            t_wrap = t % self.S
            # frequency norms and exponents
            fhatZ = self._freq_hat("Z", t_wrap)
            fhatX = self._freq_hat("X", t_wrap)
            fhatY = self._freq_hat("Y", t_wrap)

            sZ_fac = (fhatZ ** self.beta) * self.lambda_z
            sX_fac = (fhatX ** self.beta) * self.lambda_x
            sY_fac = (fhatY ** self.beta) * self.lambda_y

            # ZZ pair frequency mix helper
            def fhat_pair(b1: str, b2: str) -> float:
                f1 = self._freq_hat(b1, t_wrap)
                f2 = self._freq_hat(b2, t_wrap)
                return float(np.sqrt(0.5 * (f1 * f1 + f2 * f2)))

            # echoed-pre ZZ using bases (Z ⊕ X)
            M_echo = self._pairings(Q=Q, t=t, echo_shift=True)
            for (q, r) in M_echo:
                lq_q = lq_map(q)
                lq_r = lq_map(r)
                iZ = self.idx_Z[t_wrap, lq_q]
                iX = self.idx_X[t_wrap, lq_r]
                sgn = 1.0 if ((t + q + r) % 2 == 0) else -1.0
                mix_fac = (fhat_pair("Z", "X") ** self.mu)
                theta_zz = mix_fac * (sgn * self.gamma_Z * sZ[iZ] + self.gamma_X * sX[iX])
                # pre-echo: e^{+ i * (alpha/2) * theta ZZ} -> PauliRot with theta = -alpha * theta_zz
                qml.PauliRot(theta=-self.alpha * float(theta_zz), pauli_word="ZZ", wires=[q, r])

            # singles (tri-axis): RY, RX, RZ
            for q in range(Q):
                lq_q = lq_map(q)
                iZ = self.idx_Z[t_wrap, lq_q]
                iX = self.idx_X[t_wrap, lq_q]
                iY = self.idx_Y[t_wrap, lq_q]
                th_z = sZ_fac * sZ[iZ]
                th_x = sX_fac * sX[iX]
                th_y = sY_fac * sY[iY]
                qml.RY(phi=float(th_y), wires=q)
                qml.RX(phi=float(th_x), wires=q)
                qml.RZ(phi=float(th_z), wires=q)

            # main ZZ using bases (Y ⊕ Z)
            M_main = self._pairings(Q=Q, t=t, echo_shift=False)
            for (q, r) in M_main:
                lq_q = lq_map(q)
                lq_r = lq_map(r)
                iY = self.idx_Y[t_wrap, lq_q]
                iZ = self.idx_Z[t_wrap, lq_r]
                sgn = 1.0 if ((t + q + r) % 2 == 0) else -1.0
                mix_fac = (fhat_pair("Y", "Z") ** self.mu)
                theta_zz = mix_fac * (sgn * self.gamma_Y * sY[iY] + self.gamma_Z * sZ[iZ])
                # main: e^{- i * (1/2) * theta ZZ} -> PauliRot with theta = +theta_zz
                qml.PauliRot(theta=float(theta_zz), pauli_word="ZZ", wires=[q, r])

            # singles again (palindrome)
            for q in range(Q):
                lq_q = lq_map(q)
                iZ = self.idx_Z[t_wrap, lq_q]
                iX = self.idx_X[t_wrap, lq_q]
                iY = self.idx_Y[t_wrap, lq_q]
                th_z = sZ_fac * sZ[iZ]
                th_x = sX_fac * sX[iX]
                th_y = sY_fac * sY[iY]
                qml.RY(phi=float(th_y), wires=q)
                qml.RX(phi=float(th_x), wires=q)
                qml.RZ(phi=float(th_z), wires=q)
