import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Optional


class IDAXProc128TMv3(BaseFeatureMap):
    """IDAX‑Proc128‑TM‑v3: Spike‑Aware Procrustes, TM mask, and robust area/angle normalisation.

    Deterministic, qubit-agnostic feature map with:
      - Single global Hadamard, interleaved Z/Y layers.
      - RZ (Z-axis) with W basis; RY (Y-axis) with V basis (Procrustes-refined DCT).
      - Ring ZZ entangler (IsingZZ) with strength zeta and RX mixers.
      - Thue–Morse sign masks with cyclic shifts per layer.
      - Area scaling, deterministic clipping to avoid wrapping, and per-axis rebalance.

    Args:
        n_qubits (int): number of qubits (dynamic, any >= 1; typical evaluation at 10).
        zeta (float, optional): IsingZZ coupling strength. Default: np.pi/4.
        theta_mixer (float, optional): single-qubit mixer angle RX per layer. Default: np.pi/2.
        penalty_type (str, optional): spike surrogate for Procrustes {"p4","lse"}. Default: "p4".
        beta_penalty (float, optional): alpha scaling via alpha = beta * ||C||_F^2. Default: 1e-2.
        procrustes_steps (int, optional): projected gradient steps for Q refinement. Default: 120.
        procrustes_step_size (float, optional): step size for projected gradient. Default: 0.02.
        lse_tau (float, optional): tau for LSE penalty if used. Default: 1e-2.
        mask_shift (int, optional): cyclic shift step for TM masks per layer. Default: 17.
        use_global_H (bool, optional): apply global H at circuit start. Default: True.
        area_target_rms (float, optional): target RMS angle for scaling/clipping. Default: 0.75.
        rebalance_delta (float, optional): relative tolerance for Y vs Z rebalance. Default: 0.10.
        rebalance_cap (float, optional): max Y-scale multiplier in rebalance. Default: 1.2.
    """

    def __init__(
        self,
        n_qubits: int,
        zeta: float = np.pi / 4,
        theta_mixer: float = np.pi / 2,
        penalty_type: str = "p4",
        beta_penalty: float = 1e-2,
        procrustes_steps: int = 120,
        procrustes_step_size: float = 0.02,
        lse_tau: float = 1e-2,
        mask_shift: int = 17,
        use_global_H: bool = True,
        area_target_rms: float = 0.75,
        rebalance_delta: float = 0.10,
        rebalance_cap: float = 1.2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        # core circuit hyperparameters
        self.zeta: float = float(zeta)
        self.theta_mixer: float = float(theta_mixer)
        self.use_global_H: bool = bool(use_global_H)
        # Procrustes penalty settings
        self.penalty_type: str = str(penalty_type).lower()
        self.beta_penalty: float = float(beta_penalty)
        self.procrustes_steps: int = int(procrustes_steps)
        self.procrustes_step_size: float = float(procrustes_step_size)
        self.lse_tau: float = float(lse_tau)
        # mask & scaling
        self.mask_shift: int = int(mask_shift)
        self.area_target_rms: float = float(area_target_rms)
        self.rebalance_delta: float = float(rebalance_delta)
        self.rebalance_cap: float = float(rebalance_cap)

        # lazy-init storages
        self._N: Optional[int] = None
        self._cached_qubits: Optional[int] = None
        self._W: Optional[np.ndarray] = None
        self._C: Optional[np.ndarray] = None
        self._V: Optional[np.ndarray] = None  # Procrustes-refined orthogonal basis
        self._tm: Optional[np.ndarray] = None  # Thue–Morse ±1 mask length N
        self._Lz: Optional[int] = None
        self._Ly: Optional[int] = None
        self._s_z: Optional[np.ndarray] = None  # per-layer Z amplitudes (length Lz)
        self._s_y: Optional[np.ndarray] = None  # per-layer Y amplitudes (length Ly)
        self._theta_cap: Optional[float] = None

    # -------------------- Public optional calibration --------------------
    def calibrate(self, X_calib: np.ndarray, quantile: float = 0.999) -> None:
        """Dataset-based deterministic clipping of per-axis scales.

        Args:
            X_calib (np.ndarray): calibration inputs, shape (M, N) with values in [0,1].
            quantile (float, optional): safety quantile for |theta|. Default: 0.999.
        """
        X_calib = np.asarray(X_calib, dtype=float)
        if X_calib.ndim != 2:
            raise ValueError("X_calib must be 2D (M, N)")
        M, N = X_calib.shape
        if M == 0 or N == 0:
            return
        self._ensure_initialized(N)

        # collect absolute angle magnitudes
        abs_thetas_z = []
        abs_thetas_y = []
        for i in range(M):
            x_c = X_calib[i] - 0.5
            # Z layers
            for l in range(self._Lz):
                shift = (self.mask_shift * l) % self._N
                m = np.roll(self._tm, shift)
                s = self._s_z[l]
                for q in range(self.n_qubits):
                    idx = l * self.n_qubits + q
                    if idx >= self._N:
                        break
                    a = self._W[idx] * m
                    dot = float(np.dot(a, x_c))
                    theta = (2.0 * np.pi) * s * dot
                    abs_thetas_z.append(abs(theta))
            # Y layers
            for l in range(self._Ly):
                shift = (self.mask_shift * l) % self._N
                m = np.roll(self._tm, shift)
                s = self._s_y[l]
                for q in range(self.n_qubits):
                    idx = l * self.n_qubits + q
                    if idx >= self._N:
                        break
                    a = self._V[idx] * m
                    dot = float(np.dot(a, x_c))
                    theta = np.pi * s * dot
                    abs_thetas_y.append(abs(theta))

        if len(abs_thetas_z) > 0:
            emp_z = float(np.quantile(np.asarray(abs_thetas_z, dtype=float), quantile))
        else:
            emp_z = 0.0
        if len(abs_thetas_y) > 0:
            emp_y = float(np.quantile(np.asarray(abs_thetas_y, dtype=float), quantile))
        else:
            emp_y = 0.0

        cap = self._theta_cap if self._theta_cap is not None else self._compute_theta_cap()
        eps = 1e-12
        clip_z = 1.0 if emp_z <= eps else min(1.0, cap / emp_z)
        clip_y = 1.0 if emp_y <= eps else min(1.0, cap / emp_y)
        self._s_z = self._s_z * clip_z
        self._s_y = self._s_y * clip_y
        self._rebalance_scales()

    # -------------------- Core circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Build the quantum feature map circuit for a single input sample.

        Args:
            x (np.ndarray): input vector, shape (N,), typically N=80, values in [0,1].
        """
        x = np.asarray(x, dtype=float).ravel()
        N = int(x.size)
        if N <= 0:
            return
        self._ensure_initialized(N)

        x_c = x - 0.5  # center to [-0.5, 0.5]

        # global H once (optional)
        if self.use_global_H:
            for q in range(self.n_qubits):
                qml.H(wires=q)

        Lz, Ly = self._Lz, self._Ly
        maxL = max(Lz, Ly)

        for l in range(maxL):
            # Z-layer (RZ with W basis + TM mask)
            if l < Lz:
                shift = (self.mask_shift * l) % self._N
                m = np.roll(self._tm, shift)
                s = self._s_z[l]
                for q in range(self.n_qubits):
                    idx = l * self.n_qubits + q
                    if idx >= self._N:
                        break
                    a = self._W[idx] * m
                    angle = (2.0 * np.pi) * s * float(np.dot(a, x_c))
                    qml.RZ(phi=angle, wires=q)
                # ring entangler
                for q in range(self.n_qubits):
                    qml.IsingZZ(phi=self.zeta, wires=[q, (q + 1) % self.n_qubits])
                # mixers
                for q in range(self.n_qubits):
                    qml.RX(phi=self.theta_mixer, wires=q)

            # Y-layer (RY with V basis + TM mask)
            if l < Ly:
                shift = (self.mask_shift * l) % self._N
                m = np.roll(self._tm, shift)
                s = self._s_y[l]
                for q in range(self.n_qubits):
                    idx = l * self.n_qubits + q
                    if idx >= self._N:
                        break
                    a = self._V[idx] * m
                    angle = np.pi * s * float(np.dot(a, x_c))
                    qml.RY(phi=angle, wires=q)
                # ring entangler
                for q in range(self.n_qubits):
                    qml.IsingZZ(phi=self.zeta, wires=[q, (q + 1) % self.n_qubits])
                # mixers
                for q in range(self.n_qubits):
                    qml.RX(phi=self.theta_mixer, wires=q)

    # -------------------- Internal helpers --------------------
    def _ensure_initialized(self, N: int) -> None:
        # Trigger re-init if N or qubit count changed
        if (self._N == N) and (self._cached_qubits == self.n_qubits) and (self._W is not None) and (self._V is not None):
            return

        self._N = int(N)
        self._cached_qubits = int(self.n_qubits)

        # Orthonormal bases
        self._C = self._dct2_basis(self._N)  # DCT-II (orthonormal)
        self._W = self._walsh_or_orthonormal(self._N)  # Z-axis basis (Walsh if power-of-two else QR)
        self._V = self._compute_procrustes_Q(self._W, self._C)  # Y-axis basis

        # Thue–Morse mask sequence in {+1, -1}
        self._tm = self._thue_morse(self._N)

        # Layer counts (interleaved Z/Y)
        self._Lz = int(math.ceil(self._N / float(self.n_qubits)))
        self._Ly = int(math.ceil(self._N / float(self.n_qubits)))

        # Area scaling and deterministic clipping
        self._theta_cap = self._compute_theta_cap()
        self._compute_scales()
        self._rebalance_scales()

    def _compute_theta_cap(self) -> float:
        theta_max = np.pi / 1.1
        theta_cap = min(theta_max, 3.0 * self.area_target_rms)
        return float(theta_cap)

    def _compute_scales(self) -> None:
        # Area factor f(A) = sqrt(80 / A), with A = Q * (Lz + Ly)
        A = float(self.n_qubits * (self._Lz + self._Ly))
        fA = math.sqrt(80.0 / A) if A > 0 else 1.0

        # Theoretical worst-case dot magnitude for centered x: ||a||=1, ||x_c||_2 <= sqrt(N)/2
        max_abs_dot = math.sqrt(float(self._N)) / 2.0
        cap = self._theta_cap
        eps = 1e-12

        # Base scales per axis from cap; then multiply by area factor
        base_z = cap / (2.0 * np.pi * (max_abs_dot + eps))
        base_y = cap / (np.pi * (max_abs_dot + eps))
        s_z_val = fA * base_z
        s_y_val = fA * base_y

        self._s_z = np.full(self._Lz, s_z_val, dtype=float)
        self._s_y = np.full(self._Ly, s_y_val, dtype=float)

    def _rebalance_scales(self) -> None:
        # Per-axis mean norms (row vectors are unit norm; masks are ±1)
        mean_n_z = float(np.mean(self._s_z)) if self._s_z.size > 0 else 0.0
        mean_n_y = float(np.mean(self._s_y)) if self._s_y.size > 0 else 0.0
        if mean_n_y < (1.0 - self.rebalance_delta) * mean_n_z and mean_n_y > 0.0:
            r = min(math.sqrt(mean_n_z / mean_n_y), self.rebalance_cap)
            self._s_y = self._s_y * r

    def _compute_procrustes_Q(self, W: np.ndarray, C: np.ndarray) -> np.ndarray:
        # Penalized Procrustes via projected gradient with spike-aware penalty
        N = C.shape[0]
        # Initialization: closest orthogonal to C (but C is orthonormal already)
        U, _, Vt = np.linalg.svd(C, full_matrices=False)
        Q = U @ Vt

        alpha = float(self.beta_penalty) * (np.linalg.norm(C, ord="fro") ** 2)
        eta = self.procrustes_step_size

        for _ in range(self.procrustes_steps):
            # Euclidean gradient of F(Q) = ||C - Q||_F^2 + alpha * P(Q)
            dF = 2.0 * (Q - C)
            if self.penalty_type == "p4":
                M = W.T @ Q
                T = M * M * M  # elementwise cube
                dP = 4.0 * (W @ T.T)
                dF = dF + alpha * dP
            elif self.penalty_type == "lse":
                M = W.T @ Q
                tau = max(self.lse_tau, 1e-6)
                A = np.exp(np.abs(M) / tau)
                S = A / (np.sum(A) + 1e-30)
                dP = W @ ((S * np.sign(M) / tau).T)
                dF = dF + alpha * dP
            else:
                # default to p4 if unknown
                M = W.T @ Q
                T = M * M * M
                dP = 4.0 * (W @ T.T)
                dF = dF + alpha * dP

            Y = Q - eta * dF
            U2, _, Vt2 = np.linalg.svd(Y, full_matrices=False)
            Q = U2 @ Vt2  # projection onto O(N)
        return Q

    @staticmethod
    def _dct2_basis(N: int) -> np.ndarray:
        # Orthonormal DCT-II basis (rows indexed by k)
        k = np.arange(N, dtype=float).reshape(-1, 1)
        n = np.arange(N, dtype=float).reshape(1, -1)
        alpha = np.sqrt(2.0 / N) * np.ones((N, 1), dtype=float)
        alpha[0, 0] = np.sqrt(1.0 / N)
        M = alpha * np.cos(np.pi * (n + 0.5) * k / N)
        return M

    @staticmethod
    def _hadamard_power_two(N: int) -> np.ndarray:
        if N < 1 or (N & (N - 1)) != 0:
            raise ValueError("N must be a power of two for Hadamard")
        H = np.array([[1.0]])
        n = 1
        while n < N:
            H = np.block([[H, H], [H, -H]])
            n *= 2
        H = H / math.sqrt(N)
        return H

    @staticmethod
    def _walsh_or_orthonormal(N: int) -> np.ndarray:
        # Walsh-Hadamard if power-of-two, else deterministic QR orthonormal
        if N > 0 and (N & (N - 1)) == 0:
            return IDAXProc128TMv3._hadamard_power_two(N)
        rng = np.random.default_rng(2027)
        A = rng.standard_normal((N, N))
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d
        return Q

    @staticmethod
    def _thue_morse(N: int) -> np.ndarray:
        # Thue–Morse sequence mapped to {+1, -1}
        def bitcount(x: int) -> int:
            return bin(x).count("1")
        seq = np.fromiter(((1.0 if (bitcount(i) % 2 == 0) else -1.0) for i in range(N)), dtype=float)
        return seq
