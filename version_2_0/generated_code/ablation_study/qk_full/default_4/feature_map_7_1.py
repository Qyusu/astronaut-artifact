import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Optional


class IDAXAltMix80RS(BaseFeatureMap):
    """IDAX‑AltMix‑80RS (Q‑Agnostic, Calibrated‑Scale, Fixed‑Schedule).

    Fixed-timestep feature map with single global H, ring ZZ entanglers, alternating
    axis encoding (RZ/RY), Rudin–Shapiro masking with deterministic cyclic shifts,
    golden-angle dithers, and deterministic permutation to reduce adjacent coherence.

    Args:
        n_qubits (int): number of qubits (works for any n_qubits >= 1; evaluation target is 10)
        L_t (int, optional): number of fixed timesteps (depth driver). Default: 20.
        zeta (float, optional): ZZ entangler strength (IsingZZ(phi=zeta)). Default: np.pi/4.
        amp_z (float, optional): multiplicative dither amplitude for Z-axis channels. Default: 0.15.
        amp_y (float, optional): multiplicative dither amplitude for Y-axis channels. Default: 0.12.
        theta_mixer (float, optional): single-qubit mixer rotation. Default: np.pi/2.
        per_channel_H (bool, optional): ablation flag to apply H before each channel rotation. Default: False.
        channel_local_entangler (bool, optional): ablation flag to use local ZZ after each rotation instead of ring per timestep. Default: False.

    Notes:
        - The feature count (N) is inferred from x on the first call and cached.
        - Conservative scaling is used by default; optional dataset calibration is available via calibrate().
    """

    def __init__(
        self,
        n_qubits: int,
        L_t: int = 20,
        zeta: float = np.pi / 4,
        amp_z: float = 0.15,
        amp_y: float = 0.12,
        theta_mixer: float = np.pi / 2,
        per_channel_H: bool = False,
        channel_local_entangler: bool = False,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L_t: int = int(L_t)
        self.zeta: float = float(zeta)
        self.amp_z: float = float(amp_z)
        self.amp_y: float = float(amp_y)
        self.theta_mixer: float = float(theta_mixer)
        self.per_channel_H: bool = bool(per_channel_H)
        self.channel_local_entangler: bool = bool(channel_local_entangler)

        # lazy-init containers (filled on first call or during calibration)
        self._N: Optional[int] = None  # number of features/channels
        self._perm: Optional[np.ndarray] = None  # permutation of channels (length N)
        self._a_vectors: Optional[np.ndarray] = None  # shape (N, N), precomputed masked code vectors a^{(c')}
        self._axis_is_z: Optional[np.ndarray] = None  # bool mask of length N (True if Z-axis/ RZ)
        self._dither_z: Optional[np.ndarray] = None  # length N (only used for Z positions)
        self._dither_y: Optional[np.ndarray] = None  # length N (only used for Y positions)
        self._S: Optional[int] = None  # slots per timestep

        # gains (conservative default; may be updated by calibrate())
        self._gain_z: Optional[float] = None
        self._gain_y: Optional[float] = None

        # constants
        self._tau: float = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate

    # -------------------- Public API: optional calibration --------------------
    def calibrate(
        self,
        X_calib: np.ndarray,
        theta_target_z: Optional[float] = None,
        theta_target_y: Optional[float] = None,
        quantile: float = 0.999,
    ) -> None:
        """Calibrate axis gains using a held-out calibration fold.

        Args:
            X_calib (np.ndarray): calibration samples, shape (M, N). Values in [0,1].
            theta_target_z (float, optional): target max angle for Z-axis quantile. Default: np.pi/2.
            theta_target_y (float, optional): target max angle for Y-axis quantile. Default: np.pi/2.
            quantile (float, optional): safety quantile for absolute dot magnitudes. Default: 0.999.
        """
        if theta_target_z is None:
            theta_target_z = np.pi / 2
        if theta_target_y is None:
            theta_target_y = np.pi / 2

        X_calib = np.asarray(X_calib, dtype=float)
        if X_calib.ndim != 2:
            raise ValueError("X_calib must be 2D array (M, N)")
        M, N = X_calib.shape
        if M == 0 or N == 0:
            raise ValueError("X_calib must be non-empty")

        # ensure internal structures are ready for this N
        self._ensure_feature_space_initialized(N)

        # compute absolute dot magnitudes for calibration set
        z_positions = np.where(self._axis_is_z)[0]
        y_positions = np.where(~self._axis_is_z)[0]

        abs_dots_z = []
        abs_dots_y = []
        for i in range(M):
            x = X_calib[i]
            x_c = x - 0.5
            dots = self._a_vectors @ x_c  # shape (N,)
            if z_positions.size > 0:
                abs_dots_z.extend(np.abs(dots[z_positions]))
            if y_positions.size > 0:
                abs_dots_y.extend(np.abs(dots[y_positions]))

        eps = 1e-12
        if len(abs_dots_z) > 0:
            mx_z = np.quantile(np.asarray(abs_dots_z, dtype=float), quantile)
            self._gain_z = float(theta_target_z / ((1.0 + self.amp_z) * (mx_z + eps)))
        if len(abs_dots_y) > 0:
            mx_y = np.quantile(np.asarray(abs_dots_y, dtype=float), quantile)
            self._gain_y = float(theta_target_y / ((1.0 + self.amp_y) * (mx_y + eps)))

    # -------------------- Core circuit builder --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map for a single input.

        The input is assumed to be PCA-compressed MNIST-like data with 80 features,
        each in [0, 1]. The implementation is agnostic to the number of qubits and
        uses a fixed-timestep template independent of qubit count.

        Args:
            x (np.ndarray): input data, shape (N,), typically N=80.
        """
        x = np.asarray(x, dtype=float).ravel()
        N = int(x.size)
        if N <= 0:
            return

        # initialize codebooks, permutation, masks, dither, and conservative gains if needed
        self._ensure_feature_space_initialized(N)

        # classical pre-processing: center to [-0.5, 0.5]
        x_c = x - 0.5

        # channel angles: theta[pos] = gain_axis * dither_axis[pos] * <a_vec[pos], x_c>
        dots = self._a_vectors @ x_c  # (N,)
        thetas = np.zeros(N, dtype=float)

        # apply gains and dithers per axis
        z_mask = self._axis_is_z
        y_mask = ~z_mask
        if np.any(z_mask):
            thetas[z_mask] = self._gain_z * self._dither_z[z_mask] * dots[z_mask]
        if np.any(y_mask):
            thetas[y_mask] = self._gain_y * self._dither_y[y_mask] * dots[y_mask]

        # global Hadamard across all qubits (once)
        for q in range(self.n_qubits):
            qml.H(wires=q)

        # scheduling parameters
        L_t = self.L_t
        S = self._S  # slots per timestep

        # iterate timesteps
        for t in range(L_t):
            # 1) data-bearing single-qubit rotations for channels mapped to this timestep
            used_slots = []  # (slot_index, wire, pos, is_z_axis)
            for s in range(S):
                pos = t + L_t * s
                if pos >= N:
                    continue
                wire = s % self.n_qubits
                is_z = bool(self._axis_is_z[pos])
                angle = float(thetas[pos])

                if self.per_channel_H:
                    qml.H(wires=wire)

                if is_z:
                    qml.RZ(phi=angle, wires=wire)
                else:
                    qml.RY(phi=angle, wires=wire)

                if self.channel_local_entangler:
                    # local ZZ with the logical neighbor on the ring (wire+1 mod n_qubits)
                    qml.IsingZZ(phi=self.zeta, wires=[wire, (wire + 1) % self.n_qubits])

                used_slots.append((s, wire, pos, is_z))

            # 2) full ring entangler across all qubits (default path)
            if not self.channel_local_entangler:
                for q in range(self.n_qubits):
                    qml.IsingZZ(phi=self.zeta, wires=[q, (q + 1) % self.n_qubits])

            # 3) single-qubit mixers on the qubits that participated this timestep
            for _, wire, pos, is_z in used_slots:
                if is_z:
                    qml.RX(phi=self.theta_mixer, wires=wire)
                else:
                    qml.RY(phi=self.theta_mixer, wires=wire)

    # -------------------- Internal helpers --------------------
    def _ensure_feature_space_initialized(self, N: int) -> None:
        """Initialize data-dependent structures for feature dimension N (lazy)."""
        if self._N == N and self._a_vectors is not None:
            return

        self._N = int(N)
        # slots per timestep (fixed L_t template)
        self._S = int(math.ceil(self._N / float(self.L_t)))

        # build codebooks
        V = self._dct2_basis(self._N)  # DCT-II orthonormal basis
        W = self._walsh_or_orthonormal(self._N)  # Walsh if power-of-two, else orthonormal via QR

        # axis pattern by position parity in final (permuted) order
        axis_is_z_by_pos = np.array([(p % 2 == 0) for p in range(self._N)], dtype=bool)

        # base RS sequence (±1)
        r = self._rudin_shapiro_sequence(self._N)

        # pre-permutation vectors for greedy ordering (use position parity as in final schedule)
        pre_vecs = []  # list of length N, each an (N,) vector
        for p in range(self._N):
            shift = (13 * p) % self._N
            r_shift = np.roll(r, shift)
            base_vec = W[p] if axis_is_z_by_pos[p] else V[p]
            pre_vecs.append(base_vec * r_shift)
        pre_vecs = np.asarray(pre_vecs, dtype=float)

        # deterministic greedy permutation to minimize adjacent |dot|
        perm = self._greedy_min_adjacent_order(pre_vecs)
        self._perm = perm

        # reorder codebooks by perm so that channel index equals position after permutation
        Wp = W[perm]
        Vp = V[perm]

        # build final a-vectors, axis flags, and dithers
        a_vectors = np.zeros((self._N, self._N), dtype=float)
        axis_is_z = np.zeros(self._N, dtype=bool)
        dither_z = np.ones(self._N, dtype=float)
        dither_y = np.ones(self._N, dtype=float)

        for p in range(self._N):
            # axis by position parity in final schedule
            is_z = (p % 2 == 0)
            axis_is_z[p] = is_z

            # RS shift by position (post-permutation index)
            shift = (13 * p) % self._N
            r_shift = np.roll(r, shift)

            code_vec = Wp[p] if is_z else Vp[p]
            a_vectors[p] = code_vec * r_shift

            # golden-angle dithers by position
            frac_z = self._frac(p * self._tau)
            frac_y = self._frac((p + 1) * self._tau)
            dither_z[p] = 1.0 + self.amp_z * (2.0 * frac_z - 1.0)
            dither_y[p] = 1.0 + self.amp_y * (2.0 * frac_y - 1.0)

        self._a_vectors = a_vectors
        self._axis_is_z = axis_is_z
        self._dither_z = dither_z
        self._dither_y = dither_y

        # conservative gains (if not calibrated)
        max_abs_dot = np.sqrt(float(self._N)) / 2.0
        if self._gain_z is None:
            self._gain_z = float((np.pi / 2.0) / ((1.0 + self.amp_z) * max_abs_dot))
        if self._gain_y is None:
            self._gain_y = float((np.pi / 4.0) / ((1.0 + self.amp_y) * max_abs_dot))

    @staticmethod
    def _frac(x: float) -> float:
        return float(x - math.floor(x))

    @staticmethod
    def _rudin_shapiro_sequence(N: int) -> np.ndarray:
        """Rudin–Shapiro sequence r_n in {+1, -1} for n=0..N-1 using bitwise count of '11' occurrences."""
        def count_adjacent_ones(n: int) -> int:
            cnt = 0
            x = n
            while x:
                if (x & 0b11) == 0b11:
                    cnt += 1
                x >>= 1
            return cnt

        r = np.empty(N, dtype=int)
        for n in range(N):
            r[n] = 1 if (count_adjacent_ones(n) % 2 == 0) else -1
        return r.astype(float)

    @staticmethod
    def _dct2_basis(N: int) -> np.ndarray:
        """Create an orthonormal DCT-II basis matrix of shape (N, N)."""
        k = np.arange(N, dtype=float).reshape(-1, 1)
        n = np.arange(N, dtype=float).reshape(1, -1)
        alpha = np.sqrt(2.0 / N) * np.ones((N, 1), dtype=float)
        alpha[0, 0] = np.sqrt(1.0 / N)
        M = alpha * np.cos(np.pi * (n + 0.5) * k / N)
        return M

    @staticmethod
    def _hadamard_power_of_two(N: int) -> np.ndarray:
        """Construct normalized Hadamard matrix (Paley/Sylvester) of order N = 2^m."""
        if N < 1 or (N & (N - 1)) != 0:
            raise ValueError("N must be a power of two for Hadamard construction")
        H = np.array([[1.0]])
        n = 1
        while n < N:
            H = np.block([[H, H], [H, -H]])
            n *= 2
        H /= np.sqrt(N)
        return H

    @staticmethod
    def _walsh_or_orthonormal(N: int) -> np.ndarray:
        """Return a deterministic orthonormal basis:
        - Walsh-Hadamard if N is a power of two;
        - else QR-orthonormalized random Gaussian matrix with fixed seed.
        """
        if N > 0 and (N & (N - 1)) == 0:
            return IDAXAltMix80RS._hadamard_power_of_two(N)
        rng = np.random.default_rng(12345)
        A = rng.standard_normal((N, N))
        Q, R = np.linalg.qr(A)
        # ensure deterministic sign (make diagonal of R positive)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d
        return Q

    @staticmethod
    def _greedy_min_adjacent_order(vectors: np.ndarray) -> np.ndarray:
        """Greedy permutation minimizing adjacent |dot| between consecutive vectors.

        Args:
            vectors (np.ndarray): shape (N, D), assumed normalized or comparable scale.

        Returns:
            np.ndarray: permutation indices of length N.
        """
        N = vectors.shape[0]
        # precompute absolute similarity matrix
        S = np.abs(vectors @ vectors.T)
        np.fill_diagonal(S, np.inf)  # avoid picking self during selection

        perm = np.empty(N, dtype=int)
        used = np.zeros(N, dtype=bool)
        cur = 0  # deterministic start at 0
        for k in range(N):
            perm[k] = cur
            used[cur] = True
            if k == N - 1:
                break
            # pick next with minimal similarity to current among unused
            sim_row = S[cur].copy()
            sim_row[used] = np.inf
            nxt = int(np.argmin(sim_row))
            cur = nxt
        return perm
