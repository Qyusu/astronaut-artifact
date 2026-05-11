import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """TriAxis-AXDEC-EPE v10-CalRMS-Cayley (stability, Q-proj DCT & scaling v3)

    This feature map implements tri-axial single-qubit rotations with axis-decoupled
    frequency scaling, an echoed palindromic ZZ entangling structure, and per-sublayer
    RMS calibration for stability. It supports either canonical tiling of the 80
    features over sublayers or an optional DCT-II projection (P_Q) onto Q=n_qubits
    coordinates.

    Args:
        n_qubits (int): Number of qubits.
        q_block (int | None): Logical block size used per sublayer. If None, uses n_qubits.
        max_sublayers (int | None): Optionally truncate the total number of sublayers.
        alpha (float): Echo scaling for pre-entangler ZZ strength (0 < alpha <= 1).
        beta_x (float): Axis-decoupled frequency exponent for X-axis.
        beta_y (float): Axis-decoupled frequency exponent for Y-axis.
        beta_z (float): Axis-decoupled frequency exponent for Z-axis.
        lambda_x (float): Singles scaling for X-axis.
        lambda_y (float): Singles scaling for Y-axis.
        lambda_z (float): Singles scaling for Z-axis.
        theta_zz_scale (float): Global scale for ZZ angles before echoing.
        use_projection (bool): If True, use DCT-II projection P_Q from R^{80} -> R^{Q}.
        p99_c (float): Effective percentile denominator for C/"Z" axis coordinates.
        p99_u (float): Effective percentile denominator for U/"X" axis coordinates.
        p99_v (float): Effective percentile denominator for V/"Y" axis coordinates.
        calibrate_rms (bool): Enable per-sublayer RMS calibration of angles.
        target_rms_singles (float): Target RMS for single-qubit rotation angles.
        target_rms_zz (float): Target RMS for ZZ entangler angles.
        max_gain (float): Maximum multiplicative gain during RMS calibration.
    """

    # Fixed small numerical constants
    _EPS: float = 1e-12

    def __init__(
        self,
        n_qubits: int,
        q_block: int | None = None,
        max_sublayers: int | None = None,
        alpha: float = 0.4,
        beta_x: float = 0.7,
        beta_y: float = 0.85,
        beta_z: float = 0.6,
        lambda_x: float = 1.0,
        lambda_y: float = 1.0,
        lambda_z: float = 1.0,
        theta_zz_scale: float = 0.9,
        use_projection: bool = False,
        p99_c: float = 0.35,
        p99_u: float = 0.40,
        p99_v: float = 0.38,
        calibrate_rms: bool = True,
        target_rms_singles: float = 0.35,
        target_rms_zz: float = 0.25,
        max_gain: float = 3.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # Structural parameters
        self.Q: int = n_qubits if q_block is None else min(n_qubits, int(q_block))
        self.N_features: int = 80
        self.T_total: int = int(np.ceil(self.N_features / max(1, self.Q)))
        self.T_use: int = self.T_total if max_sublayers is None else int(min(max_sublayers, self.T_total))

        # Encoding strengths and exponents
        self.alpha: float = float(alpha)
        self.beta_x: float = float(beta_x)
        self.beta_y: float = float(beta_y)
        self.beta_z: float = float(beta_z)
        self.lambda_x: float = float(lambda_x)
        self.lambda_y: float = float(lambda_y)
        self.lambda_z: float = float(lambda_z)
        self.theta_zz_scale: float = float(theta_zz_scale)

        # Projection and standardization
        self.use_projection: bool = bool(use_projection)
        self.p99_c: float = float(p99_c)
        self.p99_u: float = float(p99_u)
        self.p99_v: float = float(p99_v)

        # Calibration settings
        self.calibrate_rms: bool = bool(calibrate_rms)
        self.target_rms_singles: float = float(target_rms_singles)
        self.target_rms_zz: float = float(target_rms_zz)
        self.max_gain: float = float(max_gain)

        # Axis-decoupled frequency baselines (deterministic)
        # These shape the per-wire frequency weights \hat f_B.
        self.freq_scale_z: float = 1.5
        self.freq_scale_x: float = 1.2
        self.freq_scale_y: float = 1.3

        # Precompute per-axis frequency vectors \hat f_B for Q wires
        self.fZ: np.ndarray = self._axis_freq(self.Q, self.freq_scale_z)
        self.fX: np.ndarray = self._axis_freq(self.Q, self.freq_scale_x)
        self.fY: np.ndarray = self._axis_freq(self.Q, self.freq_scale_y)

        # Bases C, U, V on R^Q (orthonormal)
        self.C_basis: np.ndarray = np.eye(self.Q)
        self.U_basis: np.ndarray = self._dct_square(self.Q)
        self.V_basis: np.ndarray = self._dst_square(self.Q)

        # Optional DCT-II projection P_Q from R^{80} -> R^{Q}
        self.PQ: np.ndarray | None = None
        if self.use_projection:
            self.PQ = self._dct_rows(self.N_features, self.Q)

    # ------------------------- math utilities -------------------------
    @staticmethod
    def _axis_freq(q: int, span: float) -> np.ndarray:
        """Deterministic axis frequency weights \hat f_B over Q wires.
        f[j] in [1, 1+span]."""
        if q <= 1:
            return np.array([1.0])
        idx = np.arange(q, dtype=float)
        return 1.0 + span * (idx / float(q - 1))

    @staticmethod
    def _dct_rows(N: int, Q: int) -> np.ndarray:
        """First Q rows of an orthonormal DCT-II matrix of size N x N."""
        n = np.arange(N, dtype=float)
        rows = []
        for k in range(Q):
            if k == 0:
                scale = np.sqrt(1.0 / N)
            else:
                scale = np.sqrt(2.0 / N)
            row = scale * np.cos(np.pi / N * (n + 0.5) * k)
            rows.append(row)
        return np.stack(rows, axis=0)

    @staticmethod
    def _dct_square(Q: int) -> np.ndarray:
        """Square orthonormal DCT-II matrix of size Q x Q."""
        return SeedFeatureMap._dct_rows(Q, Q)

    @staticmethod
    def _dst_square(Q: int) -> np.ndarray:
        """Square orthonormal DST-II matrix of size Q x Q."""
        if Q == 0:
            return np.zeros((0, 0))
        n = np.arange(1, Q + 1, dtype=float)
        k = np.arange(1, Q + 1, dtype=float)[:, None]
        mat = np.sin(np.pi * k * n / (Q + 1))
        mat *= np.sqrt(2.0 / (Q + 1))
        return mat

    @staticmethod
    def _rms(v: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(v)) + 0.0)) if v.size > 0 else 0.0

    def _calibrate_to_rms(self, v: np.ndarray, target: float) -> np.ndarray:
        if not self.calibrate_rms or v.size == 0:
            return v
        current = self._rms(v)
        if current < self._EPS:
            return v
        gain = np.clip(target / current, 0.0, self.max_gain)
        return v * gain

    def _pairing(self, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        q = offset
        while q + 1 < self.n_qubits:
            pairs.append((q, q + 1))
            q += 2
        return pairs

    def _block_coords(self, x: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute axis coordinates (s^C, s^U, s^V) for sublayer t.
        If projection is enabled, the same projected coordinates are reused across sublayers.
        Otherwise, we tile the 80 features into blocks of size Q and transform with C/U/V bases.
        """
        if self.use_projection:
            assert self.PQ is not None
            x_proj = self.PQ @ x  # shape (Q,)
            sC = self.C_basis @ x_proj
            sU = self.U_basis @ x_proj
            sV = self.V_basis @ x_proj
            return sC, sU, sV
        # canonical tiling
        start = t * self.Q
        end = min((t + 1) * self.Q, self.N_features)
        xb = np.zeros(self.Q, dtype=float)
        xb[: max(0, end - start)] = x[start:end]
        sC = self.C_basis @ xb
        sU = self.U_basis @ xb
        sV = self.V_basis @ xb
        return sC, sU, sV

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriAxis-AXDEC-EPE v10-CalRMS-Cayley feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Defensive handling of input
        if x.ndim != 1:
            x = np.ravel(x)
        if x.size < self.N_features:
            # zero-pad if needed
            x_pad = np.zeros(self.N_features, dtype=float)
            x_pad[: x.size] = x
            x = x_pad
        elif x.size > self.N_features:
            x = x[: self.N_features]

        # Iterate over sublayers (palindromic echoed Cayley structure)
        for t in range(self.T_use):
            # Axis coordinates
            sC, sU, sV = self._block_coords(x=x, t=t)

            # Standardize by effective percentiles (keep angles in a stable range)
            sC_std = np.clip(sC / max(self.p99_c, self._EPS), -3.5, 3.5)
            sU_std = np.clip(sU / max(self.p99_u, self._EPS), -3.5, 3.5)
            sV_std = np.clip(sV / max(self.p99_v, self._EPS), -3.5, 3.5)

            # Axis-decoupled singles angles
            thetaZ = (np.power(self.fZ, self.beta_z)) * self.lambda_z * sC_std
            thetaX = (np.power(self.fX, self.beta_x)) * self.lambda_x * sU_std
            thetaY = (np.power(self.fY, self.beta_y)) * self.lambda_y * sV_std

            # Per-sublayer RMS calibration for singles
            thetaZ = self._calibrate_to_rms(thetaZ, self.target_rms_singles)
            thetaX = self._calibrate_to_rms(thetaX, self.target_rms_singles)
            thetaY = self._calibrate_to_rms(thetaY, self.target_rms_singles)

            # Choose axis pairing for ZZ based on sublayer index (cycle C-U, U-V, V-C)
            cycle = t % 3
            if cycle == 0:
                sA_std, sB_std = sC_std, sU_std
            elif cycle == 1:
                sA_std, sB_std = sU_std, sV_std
            else:
                sA_std, sB_std = sV_std, sC_std

            # Hierarchical normalizer (RMS-based, deterministic per sublayer)
            sigma = np.sqrt((np.mean(sA_std * sA_std) + np.mean(sB_std * sB_std)) / 2.0 + self._EPS)

            # Build ZZ angles for main pairs
            pairs_main = self._pairing(offset=(t % 2))
            zz_main: List[float] = []
            for (q, r) in pairs_main:
                theta_zz = self.theta_zz_scale * (sA_std[q] + sB_std[r]) / sigma
                zz_main.append(theta_zz)
            zz_main = np.array(zz_main, dtype=float)
            zz_main = self._calibrate_to_rms(zz_main, self.target_rms_zz)

            # Echo pairs (complementary matching)
            pairs_echo = self._pairing(offset=((t + 1) % 2))
            zz_echo: List[float] = []
            for (q, r) in pairs_echo:
                theta_zz = self.theta_zz_scale * (sA_std[q] + sB_std[r]) / sigma
                zz_echo.append(theta_zz)
            zz_echo = np.array(zz_echo, dtype=float)
            zz_echo = self._calibrate_to_rms(zz_echo, self.target_rms_zz)

            # Pre-echo entanglers (positive sign in exponent -> negative phi for IsingZZ)
            for (idx, (q, r)) in enumerate(pairs_echo):
                phi = -self.alpha * float(zz_echo[idx])
                qml.IsingZZ(phi=phi, wires=[q, r])

            # Singles layer (tri-axial): RY then RX then RZ
            for q in range(self.n_qubits):
                qml.RY(phi=float(thetaY[q]), wires=q)
                qml.RX(phi=float(thetaX[q]), wires=q)
                qml.RZ(phi=float(thetaZ[q]), wires=q)

            # Main entanglers
            for (idx, (q, r)) in enumerate(pairs_main):
                phi = float(zz_main[idx])
                qml.IsingZZ(phi=phi, wires=[q, r])

            # Second singles layer (palindrome)
            for q in range(self.n_qubits):
                qml.RY(phi=float(thetaY[q]), wires=q)
                qml.RX(phi=float(thetaX[q]), wires=q)
                qml.RZ(phi=float(thetaZ[q]), wires=q)
