import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """TriAxis-AXDEC-EPE v10-BandNorm-Interleave

    Tri-axial single-qubit encodings with axis-decoupled frequency exponents, echoed
    palindromic ZZ structure, orthonormal block projections, band-based per-pair
    normalization, and interleaved wire mapping. Deterministic and scalable to any
    number of qubits. Defaults target n_qubits=10.

    Args:
        n_qubits (int): Number of qubits (wires).
        block_size (int): Size B for orthonormal block projections of the 80-D input.
        max_sublayers (int|None): Optional truncation of total sublayers T=ceil(80/n_qubits).
        alpha (float): Echo scaling for pre-entangler ZZ strength.
        beta_x (float): Frequency exponent for X-axis singles.
        beta_y (float): Frequency exponent for Y-axis singles.
        beta_z (float): Frequency exponent for Z-axis singles.
        lambda_x (float): Global singles scale for X-axis.
        lambda_y (float): Global singles scale for Y-axis.
        lambda_z (float): Global singles scale for Z-axis.
        theta_zz_scale (float): Global ZZ scale (Θ_ZZ).
        shrink_lambda (float): Shrinkage for per-pair ZZ normalizer toward global median.
        eta_floor (float): Fraction of global median used as a robustness floor for ZZ scale.
        interleave_wires (bool): If True, logical->physical wire map w=(q+t) mod n_qubits per sublayer.
    """

    # numerical epsilon
    _EPS: float = 1e-12

    def __init__(
        self,
        n_qubits: int,
        block_size: int = 8,
        max_sublayers: int | None = None,
        alpha: float = 0.6,
        beta_x: float = 0.7,
        beta_y: float = 0.85,
        beta_z: float = 0.6,
        lambda_x: float = 1.0,
        lambda_y: float = 1.0,
        lambda_z: float = 1.0,
        theta_zz_scale: float = 0.25,
        shrink_lambda: float = 0.7,
        eta_floor: float = 0.07,
        interleave_wires: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core
        self.n_qubits: int = int(n_qubits)
        self.N_features: int = 80

        # structure
        self.block_size: int = int(max(1, block_size))
        self.T_blocks: int = int(np.ceil(self.N_features / float(self.block_size)))
        self.T_total: int = int(np.ceil(self.N_features / float(self.n_qubits)))
        self.T_use: int = self.T_total if max_sublayers is None else int(min(max_sublayers, self.T_total))
        self.interleave_wires: bool = bool(interleave_wires)

        # singles hyperparameters
        self.beta_x: float = float(beta_x)
        self.beta_y: float = float(beta_y)
        self.beta_z: float = float(beta_z)
        self.lambda_x: float = float(lambda_x)
        self.lambda_y: float = float(lambda_y)
        self.lambda_z: float = float(lambda_z)

        # ZZ hyperparameters
        self.alpha: float = float(alpha)
        self.theta_zz_scale: float = float(theta_zz_scale)
        self.shrink_lambda: float = float(shrink_lambda)
        self.eta_floor: float = float(eta_floor)

        # axis frequency spans (deterministic)
        self.freq_span_x: float = 1.2
        self.freq_span_y: float = 1.3
        self.freq_span_z: float = 1.5

        # precompute axis frequency vectors over wires
        self.fX: np.ndarray = self._axis_freq(self.n_qubits, self.freq_span_x)
        self.fY: np.ndarray = self._axis_freq(self.n_qubits, self.freq_span_y)
        self.fZ: np.ndarray = self._axis_freq(self.n_qubits, self.freq_span_z)

        # band-based p99 denominators per axis (deterministic defaults)
        # Larger value => stronger downscaling for that band
        self._p99_Z_band = {"L": 0.35, "M": 0.45, "H": 0.60}
        self._p99_X_band = {"L": 0.40, "M": 0.50, "H": 0.65}
        self._p99_Y_band = {"L": 0.38, "M": 0.48, "H": 0.62}

        # per-band surrogate variance weights for ZZ scaling (deterministic)
        self._sigma_band = {"L": 1.00, "M": 1.20, "H": 1.50}

        # construct orthonormal block transforms for each axis
        self.P_blocks_Z: List[np.ndarray] = []
        self.P_blocks_X: List[np.ndarray] = []
        self.P_blocks_Y: List[np.ndarray] = []
        for _ in range(self.T_blocks):
            self.P_blocks_Z.append(self._ortho_block(self.block_size, prefer="hadamard"))
            self.P_blocks_X.append(self._ortho_block(self.block_size, prefer="dct"))
            self.P_blocks_Y.append(self._ortho_block(self.block_size, prefer="dst"))

        # band labels per projected coordinate (length 80), deterministic tertiles within block
        self.band_labels: List[str] = self._compute_band_labels(self.block_size, self.N_features)

        # per-feature p99 denominators derived from bands
        self.p99Z_full: np.ndarray = self._p99_full_from_bands(self.band_labels, self._p99_Z_band)
        self.p99X_full: np.ndarray = self._p99_full_from_bands(self.band_labels, self._p99_X_band)
        self.p99Y_full: np.ndarray = self._p99_full_from_bands(self.band_labels, self._p99_Y_band)

    # ---------------- utilities -----------------
    @staticmethod
    def _axis_freq(q: int, span: float) -> np.ndarray:
        if q <= 1:
            return np.array([1.0])
        idx = np.arange(q, dtype=float)
        return 1.0 + span * (idx / float(q - 1))

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        # Sylvester construction for powers of two
        if n == 1:
            return np.array([[1.0]])
        if (n & (n - 1)) != 0:
            raise ValueError("Hadamard size must be a power of two")
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        H /= np.sqrt(n)
        return H

    @staticmethod
    def _dct_square(n: int) -> np.ndarray:
        m = np.arange(n, dtype=float)
        M = []
        for k in range(n):
            if k == 0:
                scale = np.sqrt(1.0 / n)
            else:
                scale = np.sqrt(2.0 / n)
            row = scale * np.cos(np.pi / n * (m + 0.5) * k)
            M.append(row)
        return np.stack(M, axis=0)

    @staticmethod
    def _dst_square(n: int) -> np.ndarray:
        if n == 0:
            return np.zeros((0, 0))
        m = np.arange(1, n + 1, dtype=float)
        k = np.arange(1, n + 1, dtype=float)[:, None]
        M = np.sin(np.pi * k * m / (n + 1))
        M *= np.sqrt(2.0 / (n + 1))
        return M

    def _ortho_block(self, B: int, prefer: str = "hadamard") -> np.ndarray:
        if prefer == "hadamard" and (B & (B - 1)) == 0:
            return self._hadamard(B)
        if prefer == "dct":
            return self._dct_square(B)
        if prefer == "dst":
            return self._dst_square(B)
        # fallback
        return self._dct_square(B)

    @staticmethod
    def _compute_band_labels(B: int, N: int) -> List[str]:
        labels: List[str] = []
        T_blocks = int(np.ceil(N / float(B)))
        for t in range(T_blocks):
            for r in range(B):
                idx = t * B + r
                if idx >= N:
                    break
                # tertiles by index r within block
                # low: [0, floor(B/3)-1], mid: [floor(B/3), floor(2B/3)-1], high: [floor(2B/3), B-1]
                r1 = int(np.floor(B / 3))
                r2 = int(np.floor(2 * B / 3))
                if r < r1:
                    labels.append("L")
                elif r < r2:
                    labels.append("M")
                else:
                    labels.append("H")
        return labels

    @staticmethod
    def _p99_full_from_bands(bands: List[str], lut: dict) -> np.ndarray:
        vals = [float(lut[b]) for b in bands]
        return np.asarray(vals, dtype=float)

    def _project_full(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # apply orthonormal block transforms independently on each block (length 80 total)
        B = self.block_size
        T_blocks = self.T_blocks
        uZ = np.zeros(self.N_features, dtype=float)
        uX = np.zeros(self.N_features, dtype=float)
        uY = np.zeros(self.N_features, dtype=float)
        for t in range(T_blocks):
            start = t * B
            end = min((t + 1) * B, self.N_features)
            xb = np.zeros(B, dtype=float)
            xb[: max(0, end - start)] = x[start:end]
            uZ_block = self.P_blocks_Z[t] @ xb
            uX_block = self.P_blocks_X[t] @ xb
            uY_block = self.P_blocks_Y[t] @ xb
            uZ[start:end] = uZ_block[: max(0, end - start)]
            uX[start:end] = uX_block[: max(0, end - start)]
            uY[start:end] = uY_block[: max(0, end - start)]
        return uZ, uX, uY

    def _logical_to_wire(self, q: int, t: int) -> int:
        if self.interleave_wires:
            return (q + t) % self.n_qubits
        return q

    def _neighbor_pairs(self, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        i = offset
        while i + 1 < self.n_qubits:
            pairs.append((i, i + 1))
            i += 2
        return pairs

    def _pair_sigma_stats(self, bands_by_wire: List[str], pairs: List[Tuple[int, int]]) -> Tuple[float, float]:
        raw_vals = []
        for (a, b) in pairs:
            si = float(self._sigma_band[bands_by_wire[a]])
            sj = float(self._sigma_band[bands_by_wire[b]])
            raw_vals.append(np.sqrt(si * si + sj * sj))
        if len(raw_vals) == 0:
            return 1.0, 1.0
        raw_vals = np.asarray(raw_vals, dtype=float)
        sigma_global = float(np.median(raw_vals))
        sigma_floor = max(self._EPS, self.eta_floor * sigma_global)
        return sigma_global, sigma_floor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the TriAxis-AXDEC-EPE v10-BandNorm-Interleave circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input to length 80
        if x.ndim != 1:
            x = np.ravel(x)
        if x.size < self.N_features:
            x_pad = np.zeros(self.N_features, dtype=float)
            x_pad[: x.size] = x
            x = x_pad
        elif x.size > self.N_features:
            x = x[: self.N_features]

        # projected coordinates for each axis over all 80 features
        uZ_full, uX_full, uY_full = self._project_full(x=x)

        # iterate sublayers
        T = self.T_use
        Q = self.n_qubits
        for t in range(T):
            start = t * Q
            end = min((t + 1) * Q, self.N_features)
            L = end - start

            # gather tiles and denominators (zero-padded when beyond 80)
            sZ = np.zeros(Q, dtype=float)
            sX = np.zeros(Q, dtype=float)
            sY = np.zeros(Q, dtype=float)
            dZ = np.ones(Q, dtype=float)
            dX = np.ones(Q, dtype=float)
            dY = np.ones(Q, dtype=float)
            bands_tile: List[str] = ["L"] * Q
            if L > 0:
                sZ[:L] = uZ_full[start:end]
                sX[:L] = uX_full[start:end]
                sY[:L] = uY_full[start:end]
                dZ[:L] = self.p99Z_full[start:end]
                dX[:L] = self.p99X_full[start:end]
                dY[:L] = self.p99Y_full[start:end]
                bands_tile[:L] = self.band_labels[start:end]

            # standardize per-axis
            sZ_std = sZ / np.clip(dZ, self._EPS, None)
            sX_std = sX / np.clip(dX, self._EPS, None)
            sY_std = sY / np.clip(dY, self._EPS, None)

            # axis-decoupled singles (logical order q=0..Q-1)
            thetaZ_log = (np.power(self.fZ, self.beta_z)) * self.lambda_z * sZ_std
            thetaX_log = (np.power(self.fX, self.beta_x)) * self.lambda_x * sX_std
            thetaY_log = (np.power(self.fY, self.beta_y)) * self.lambda_y * sY_std

            # map logical singles to physical wires (interleave)
            thetaZ_wire = np.zeros(Q, dtype=float)
            thetaX_wire = np.zeros(Q, dtype=float)
            thetaY_wire = np.zeros(Q, dtype=float)
            sZ_std_wire = np.zeros(Q, dtype=float)
            sX_std_wire = np.zeros(Q, dtype=float)
            sY_std_wire = np.zeros(Q, dtype=float)
            bands_by_wire: List[str] = ["L"] * Q
            for q in range(Q):
                w = self._logical_to_wire(q=q, t=t)
                thetaZ_wire[w] = float(thetaZ_log[q])
                thetaX_wire[w] = float(thetaX_log[q])
                thetaY_wire[w] = float(thetaY_log[q])
                sZ_std_wire[w] = float(sZ_std[q])
                sX_std_wire[w] = float(sX_std[q])
                sY_std_wire[w] = float(sY_std[q])
                bands_by_wire[w] = bands_tile[q]

            # choose axis pair for ZZ this sublayer
            cycle = t % 3
            if cycle == 0:
                sA_wire = sZ_std_wire
                sB_wire = sX_std_wire
            elif cycle == 1:
                sA_wire = sX_std_wire
                sB_wire = sY_std_wire
            else:
                sA_wire = sY_std_wire
                sB_wire = sZ_std_wire

            # build pair sets (main and echo)
            pairs_main = self._neighbor_pairs(offset=(t % 2))
            pairs_echo = self._neighbor_pairs(offset=((t + 1) % 2))

            # compute robust pair sigmas (global median and floor for stability)
            sigma_global_main, sigma_floor_main = self._pair_sigma_stats(bands_by_wire, pairs_main)
            sigma_global_echo, sigma_floor_echo = self._pair_sigma_stats(bands_by_wire, pairs_echo)

            # echoed pre-entanglers (positive sign in exponent => negative phi)
            for (q1, q2) in pairs_echo:
                si = float(self._sigma_band[bands_by_wire[q1]])
                sj = float(self._sigma_band[bands_by_wire[q2]])
                sigma_raw = np.sqrt(si * si + sj * sj)
                sigma_shrunk = self.shrink_lambda * sigma_raw + (1.0 - self.shrink_lambda) * sigma_global_echo
                sigma_shrunk = max(sigma_shrunk, sigma_floor_echo)
                theta_zz = self.theta_zz_scale * (sA_wire[q1] + sB_wire[q2]) / np.clip(sigma_shrunk, self._EPS, None)
                phi = -self.alpha * float(theta_zz)
                qml.IsingZZ(phi=phi, wires=[q1, q2])

            # singles block (tri-axis)
            for w in range(Q):
                qml.RY(phi=float(thetaY_wire[w]), wires=w)
                qml.RX(phi=float(thetaX_wire[w]), wires=w)
                qml.RZ(phi=float(thetaZ_wire[w]), wires=w)

            # main entanglers
            for (q1, q2) in pairs_main:
                si = float(self._sigma_band[bands_by_wire[q1]])
                sj = float(self._sigma_band[bands_by_wire[q2]])
                sigma_raw = np.sqrt(si * si + sj * sj)
                sigma_shrunk = self.shrink_lambda * sigma_raw + (1.0 - self.shrink_lambda) * sigma_global_main
                sigma_shrunk = max(sigma_shrunk, sigma_floor_main)
                theta_zz = self.theta_zz_scale * (sA_wire[q1] + sB_wire[q2]) / np.clip(sigma_shrunk, self._EPS, None)
                qml.IsingZZ(phi=float(theta_zz), wires=[q1, q2])

            # second singles (palindrome)
            for w in range(Q):
                qml.RY(phi=float(thetaY_wire[w]), wires=w)
                qml.RX(phi=float(thetaX_wire[w]), wires=w)
                qml.RZ(phi=float(thetaZ_wire[w]), wires=w)
