import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Dict, Tuple, List
import math


class ZcaMixEchoStrideEqRMK995FeatureMap(BaseFeatureMap):
    """ZCA-MixEcho-StrideEq-RMK99.5 feature map.

    This feature map implements a depth-L, stride-structured echoed entangling template
    with linear data upload and deterministic mask/row scheduling. It is designed to be
    independent of the number of qubits and to work dynamically for any ``n_qubits``.

    The preprocessing L(x - mu) (ZCA + percentile scaling) and stride equalization are
    provided via parameters that can be set offline. If not provided, robust defaults
    keep the map linear and sample-independent (L=I, mu=0, fixed encode strength).

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): circuit depth (number of layers). Defaults to 4.
        theta_cap (float, optional): absolute cap for all rotation angles. Defaults to 0.95*np.pi.
        stride_set (Tuple[int, ...], optional): logical stride set. Defaults to (1, 2, 4).
        mask_bank_size (int, optional): number of ±1 masks in the bank. Defaults to 128.
        encode_strength (Optional[float], optional): global linear encoding strength.
            If None, it is set adaptively to 0.55*theta_cap/sqrt(d) at first call. Defaults to None.
        seed (int, optional): RNG seed for deterministic mask/row scheduling. Defaults to 13.
        use_hadamard_preamble (bool, optional): if True, apply H to all qubits before the first layer
            to improve mixing on state-preparation. Defaults to True.
        L_matrix (Optional[np.ndarray], optional): fixed linear preprocessing matrix L (d x d).
            If None, set to identity at first call. Defaults to None.
        mu (Optional[np.ndarray], optional): mean vector for centering (length d). If None, set to zeros at first call.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        theta_cap: float = 0.95 * np.pi,
        stride_set: Tuple[int, ...] = (1, 2, 4),
        mask_bank_size: int = 128,
        encode_strength: Optional[float] = None,
        seed: int = 13,
        use_hadamard_preamble: bool = True,
        L_matrix: Optional[np.ndarray] = None,
        mu: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.theta_cap: float = float(theta_cap)
        self.stride_set: Tuple[int, ...] = tuple(stride_set)
        self.mask_bank_size: int = int(mask_bank_size)
        self.encode_strength: Optional[float] = encode_strength
        self.seed: int = int(seed)
        self.use_hadamard_preamble: bool = bool(use_hadamard_preamble)

        # Offline-calibration placeholders (can be set by user via calibrate())
        self._L_user: Optional[np.ndarray] = None if L_matrix is None else np.array(L_matrix, dtype=float)
        self._mu_user: Optional[np.ndarray] = None if mu is None else np.array(mu, dtype=float)

        # Internal, lazily initialized structures bound to the input dimension d
        self._dim_ready: Optional[int] = None
        self._L: Optional[np.ndarray] = None  # (d, d)
        self._mu: Optional[np.ndarray] = None  # (d,)
        self._mask_bank: Optional[np.ndarray] = None  # (M, d) with entries in {-1, +1}
        self._rows_by_stride: Dict[int, np.ndarray] = {}  # s -> (N_rows=d, d)
        self._rng = np.random.RandomState(self.seed)

        # Gate classes used in scheduling
        self._gate_classes: Tuple[str, ...] = ("pre", "cenA", "cenB", "post")
        # Gray upload sequence for axis selection
        self._gray_axes: Tuple[str, ...] = ("X", "Y", "Z", "Y")

        # Deterministic scheduling constants (co-prime choices applied lazily)
        self._sched_constants_ready = False
        self._sched_consts: Dict[str, Tuple[int, int, int]] = {}
        # class -> (a_g, b_g, c_g)

    # ------------------------ Public auxiliary setters ------------------------
    def calibrate(self, L: Optional[np.ndarray] = None, mu: Optional[np.ndarray] = None) -> None:
        """Optionally set preprocessing parameters from offline calibration.

        Args:
            L (Optional[np.ndarray], optional): Linear preprocessing matrix (d x d). Defaults to None.
            mu (Optional[np.ndarray], optional): Mean vector (d,). Defaults to None.
        """
        if L is not None:
            self._L_user = np.array(L, dtype=float)
        if mu is not None:
            self._mu_user = np.array(mu, dtype=float)
        # Recompute lazy state on next call
        self._dim_ready = None

    # ------------------------ Internal helpers ------------------------
    def _gcd(self, a: int, b: int) -> int:
        return math.gcd(a, b)

    def _choose_coprime(self, start: int, m: int) -> int:
        k = max(1, int(start))
        for _ in range(4 * m + 7):
            if self._gcd(k, m) == 1:
                return k
            k += 1
        # Fallback worst case
        return 1

    def _ensure_sched_constants(self, M: int) -> None:
        if self._sched_constants_ready:
            return
        # Choose deterministic co-prime constants per gate class relative to M
        bases_a = {"pre": 3, "cenA": 5, "cenB": 7, "post": 9}
        bases_b = {"pre": 11, "cenA": 13, "cenB": 17, "post": 19}
        bases_c = {"pre": 23, "cenA": 29, "cenB": 31, "post": 37}
        for g in self._gate_classes:
            a_g = self._choose_coprime(bases_a[g], M)
            b_g = self._choose_coprime(bases_b[g], M)
            # c_g can be any integer; keep small and deterministic
            c_g = bases_c[g] % M
            self._sched_consts[g] = (a_g, b_g, c_g)
        self._sched_constants_ready = True

    def _build_mask_bank(self, d: int) -> np.ndarray:
        # Deterministic ±1 mask bank with low pairwise correlation in expectation
        mb = self._rng.choice([-1.0, 1.0], size=(self.mask_bank_size, d))
        return mb

    def _build_rows_for_stride(self, d: int, s: int) -> np.ndarray:
        # Finite-difference family per stride: [-1, 0, +1] at (j, j+s, j+2s)
        rows = np.zeros((d, d), dtype=float)
        for j in range(d):
            a = j % d
            b = (j + s) % d
            c = (j + 2 * s) % d
            rows[j, a] = -1.0
            rows[j, b] = 0.0
            rows[j, c] = +1.0
            # L2 normalize each row (norm sqrt(2))
            rows[j, :] /= np.linalg.norm(rows[j, :]) + 1e-12
        return rows

    def _ensure_initialized(self, d: int) -> None:
        if self._dim_ready == d:
            return
        # Set L and mu from user or robust defaults
        if self._L_user is not None:
            assert self._L_user.shape == (d, d), "L shape mismatch"
            self._L = self._L_user.copy()
        else:
            self._L = np.eye(d, dtype=float)
        if self._mu_user is not None:
            assert self._mu_user.shape == (d,), "mu shape mismatch"
            self._mu = self._mu_user.copy()
        else:
            self._mu = np.zeros((d,), dtype=float)

        # Adaptive default encoding strength if not set
        if self.encode_strength is None:
            self._enc_strength = 0.55 * self.theta_cap / (np.sqrt(float(d)) + 1e-12)
        else:
            self._enc_strength = float(self.encode_strength)

        # Build mask bank and schedule constants
        self._mask_bank = self._build_mask_bank(d)
        self._ensure_sched_constants(self.mask_bank_size)

        # Build rows per stride
        self._rows_by_stride = {}
        for s in self.stride_set:
            self._rows_by_stride[s] = self._build_rows_for_stride(d=d, s=int(s))

        self._dim_ready = d

    def _axis_op(self, axis: str):
        if axis == "X":
            return qml.RX
        if axis == "Y":
            return qml.RY
        return qml.RZ

    def _axis_for_pre(self, l: int, q: int) -> str:
        return self._gray_axes[(l + q) % len(self._gray_axes)]

    def _axis_for_post(self, l: int, q: int) -> str:
        return self._gray_axes[(l + 2 * q + 1) % len(self._gray_axes)]

    def _alpha_sign(self, g: str, l: int, q: int) -> float:
        # Deterministic +/- sign to diversify axes
        base = {"pre": 0, "cenA": 1, "cenB": 2, "post": 3}[g]
        return 1.0 if ((l + q + base) % 2 == 0) else -1.0

    def _row_index(self, d: int, l: int, q: int) -> int:
        # Mixed linear congruential selection into [0, d)
        return (7 * l + 13 * q + 5) % d

    def _mask_index(self, g: str, l: int, q: int) -> int:
        a_g, b_g, c_g = self._sched_consts[g]
        return (a_g * l + b_g * q + c_g) % self.mask_bank_size

    def _angle_linear(self, y: np.ndarray, g: str, l: int, q: int, s: int) -> float:
        # Compute theta = alpha * scale_g * <r_tilde, y>, then clip to +/- theta_cap
        d = y.shape[0]
        rows_s = self._rows_by_stride[s]
        r_idx = self._row_index(d=d, l=l, q=q)
        r = rows_s[r_idx]  # already unit-norm
        m = self._mask_bank[self._mask_index(g=g, l=l, q=q)]
        r_tilde = r * m  # sign mask, norm preserved

        # Gate-class multipliers (post is slightly reduced to avoid over-rotation)
        g_mul = {"pre": 1.0, "cenA": 1.0, "cenB": 1.0, "post": 0.85}[g]
        alpha = self._alpha_sign(g=g, l=l, q=q)
        val = float(np.dot(r_tilde, y))
        theta = alpha * self._enc_strength * g_mul * val
        # Cap angles
        if theta > self.theta_cap:
            theta = self.theta_cap
        elif theta < -self.theta_cap:
            theta = -self.theta_cap
        return theta

    # ------------------------ Quantum circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Determine input dimension and lazily initialize structures
        d = int(x.shape[0])
        self._ensure_initialized(d=d)

        # Linear preprocessing: y = L @ (x - mu)
        y = self._L.dot(x - self._mu)

        n = self.n_qubits

        # Optional Hadamard preamble for superposition
        if self.use_hadamard_preamble:
            for q in range(n):
                qml.H(wires=q)

        # Layered template
        for l in range(self.depth):
            # Pre-upload single-qubit rotations
            for q in range(n):
                s_q = self.stride_set[q % len(self.stride_set)]
                theta_pre = self._angle_linear(y=y, g="pre", l=l, q=q, s=s_q)
                ax = self._axis_for_pre(l=l, q=q)
                self._axis_op(ax)(phi=theta_pre, wires=q)

            # Echo-A shells: CZ-echoed windows over strides, disjoint covering
            for s in self.stride_set:
                step = 2 * s
                for k in range(0, n, max(1, step)):
                    a = k % n
                    b = (k + s) % n
                    c = (k + 2 * s) % n
                    # Echo between a-b with center rotation on b
                    qml.CZ(wires=[a, b])
                    theta_A_b = self._angle_linear(y=y, g="cenA", l=l, q=b, s=s)
                    qml.RX(phi=theta_A_b, wires=b)
                    qml.CZ(wires=[a, b])
                    # Echo between b-c with center rotation on c
                    qml.CZ(wires=[b, c])
                    theta_A_c = self._angle_linear(y=y, g="cenA", l=l, q=c, s=s)
                    qml.RY(phi=theta_A_c, wires=c)
                    qml.CZ(wires=[b, c])

            # Echo-B shells: shifted CNOT ladders over strides
            for s in self.stride_set:
                offset = s % n
                step = 2 * s
                for t in range(offset, offset + n, max(1, step)):
                    a = t % n
                    b = (t + s) % n
                    qml.CNOT(wires=[a, b])
                    theta_B_b = self._angle_linear(y=y, g="cenB", l=l, q=b, s=s)
                    qml.RZ(phi=theta_B_b, wires=b)
                    qml.CNOT(wires=[a, b])

            # Post-upload single-qubit rotations
            for q in range(n):
                s_q = self.stride_set[q % len(self.stride_set)]
                theta_post = self._angle_linear(y=y, g="post", l=l, q=q, s=s_q)
                ax = self._axis_for_post(l=l, q=q)
                self._axis_op(ax)(phi=theta_post, wires=q)
