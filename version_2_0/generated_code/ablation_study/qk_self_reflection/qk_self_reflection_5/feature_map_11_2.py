import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Optional, Tuple
import pennylane as qml


class ABShiftAmpStrideRMK99FeatureMap(BaseFeatureMap):
    """AB‑Shift‑AmpStride‑RMK99 feature map.

    Fixed-depth, stride-aware linear embeddings with alternating CZ/CNOT echo shells
    and deterministic RM/Kerdock-like sign masks (Hadamard surrogate) in 80-D space.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of layers. Defaults to 3.
        angle_scale (float, optional): global angle multiplier. Defaults to 1.0.
        layer_decay (float, optional): per-layer decay (multiplicative). Defaults to 0.96.
        scale_diag (Optional[np.ndarray], optional): optional offline diagonal scaling S of shape (80,).
            If None, identity is used. Defaults to None.
    """

    FEATURE_DIM: int = 80

    # per-gate-class base coefficients (as multiples of pi)
    PRE_COEFF_PI: float = 0.45
    POST_COEFF_PI: float = 0.40
    A_COEFF_PI: float = 0.42
    B_COEFF_PI: float = 0.40

    # global clamp
    THETA_CAP_GLOBAL: float = 0.95 * np.pi

    # stride set and multipliers (AmpStride)
    STRIDES: Tuple[int, ...] = (1, 2, 4)
    STRIDE_MULTS: Dict[int, float] = {1: 1.05, 2: 1.00, 4: 0.95}

    # mask bank size (Hadamard surrogate for RM/Kerdock); power of two
    MASK_BANK_SIZE: int = 256

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        angle_scale: float = 1.0,
        layer_decay: float = 0.96,
        scale_diag: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.angle_scale: float = float(angle_scale)
        self.layer_decay: float = float(layer_decay)

        # offline diagonal scaling S (if provided), else identity
        if scale_diag is None:
            self.scale_diag: np.ndarray = np.ones(self.FEATURE_DIM, dtype=float)
        else:
            s = np.array(scale_diag, dtype=float).reshape(-1)
            if s.size != self.FEATURE_DIM:
                raise ValueError(f"scale_diag must have shape (80,), got {s.shape}")
            # safeguard: avoid zeros
            s = np.where(np.abs(s) < 1e-12, 1.0, s)
            self.scale_diag = s

        # build stride-specific sparse triad rows and norms
        self.R_by_stride, self.R_abs_sums = self._build_rows_by_stride(self.FEATURE_DIM, self.STRIDES)

        # Hadamard-based ±1 mask bank (cropped to 80 columns)
        self.M: np.ndarray = self._build_mask_bank(self.MASK_BANK_SIZE, self.FEATURE_DIM)

        # layer index parameters (a_l, b_l) per stride (a coprime to 80)
        self.idx_params: Dict[int, Tuple[List[int], List[int]]] = {}
        for s in self.STRIDES:
            self.idx_params[s] = self._layer_index_params(self.depth, self.FEATURE_DIM, stride=s)

        # mask index schedules per gate class and stride (odd constants ensure coprime to 256)
        # m_idx = (a*l + b*q + c) mod MASK_BANK_SIZE
        self.mask_idx_params: Dict[str, Dict[int, Tuple[int, int, int]]] = {
            "pre": {1: (3, 5, 17), 2: (7, 11, 29), 4: (9, 13, 37)},
            "post": {1: (15, 21, 45), 2: (19, 27, 63), 4: (23, 31, 81)},
            "A": {1: (25, 33, 99), 2: (27, 39, 117), 4: (29, 41, 135)},
            "B": {1: (35, 43, 153), 2: (37, 47, 171), 4: (41, 51, 189)},
        }

        # per-gate-class base coefficients in radians
        self.c_pre: float = self.angle_scale * self.PRE_COEFF_PI * np.pi
        self.c_post: float = self.angle_scale * self.POST_COEFF_PI * np.pi
        self.c_A: float = self.angle_scale * self.A_COEFF_PI * np.pi
        self.c_B: float = self.angle_scale * self.B_COEFF_PI * np.pi

        # per-layer amplitude multipliers (decay schedule)
        self.layer_amp: List[float] = [self.layer_decay**l for l in range(self.depth)]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare 80-D vector and apply fixed diagonal scaling
        x_vec = np.zeros(self.FEATURE_DIM, dtype=float)
        x_in = np.asarray(x, dtype=float).reshape(-1)
        L = min(x_in.size, self.FEATURE_DIM)
        x_vec[:L] = x_in[:L]
        x_scaled = x_vec * self.scale_diag

        for l in range(self.depth):
            stride = self.STRIDES[l % len(self.STRIDES)]

            # T_l Clifford-like bracket: Hadamard on checkerboard pattern (self-inverse)
            for q in range(self.n_qubits):
                if ((q + l) % 2) == 0:
                    qml.Hadamard(wires=q)

            # pre-rotations (checkerboard axes)
            for q in range(self.n_qubits):
                th_pre = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="pre", stride=stride)
                th_pre *= self.layer_amp[l]
                if ((l + q) % 2) == 0:
                    qml.RX(phi=th_pre, wires=q)
                else:
                    qml.RY(phi=th_pre, wires=q)

            # central echo shell: alternate A (CZ) and B (CNOT) with stride-shifted windows
            if (l % 2) == 0:
                # Echo-A (CZ) with RX echoes
                self._echo_A_CZ(l=l, stride=stride, x_scaled=x_scaled)
            else:
                # Echo-B (CNOT) with RY target echoes
                self._echo_B_CNOT(l=l, stride=stride, x_scaled=x_scaled)

            # post-rotations (mix Z/X axes)
            for q in range(self.n_qubits):
                th_post = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="post", stride=stride)
                th_post *= self.layer_amp[l]
                if ((l + q) % 2) == 0:
                    qml.RZ(phi=th_post, wires=q)
                else:
                    qml.RX(phi=th_post, wires=q)

            # T_l^† bracket (Hadamard again)
            for q in range(self.n_qubits):
                if ((q + l) % 2) == 0:
                    qml.Hadamard(wires=q)

    # --------------------------- helpers ---------------------------
    def _theta(self, x_scaled: np.ndarray, l: int, q: int, gate_class: str, stride: int) -> float:
        """Compute linear angle for gate instance (g,l,q) with stride-aware masking and scaling."""
        a_layers, b_layers = self.idx_params[stride]
        k = (a_layers[l] * q + b_layers[l]) % self.FEATURE_DIM
        base_row = self.R_by_stride[stride][k]

        # select mask index for gate class and stride
        ag, bg, cg = self.mask_idx_params[gate_class][stride]
        m_idx = (ag * l + bg * q + cg) % self.MASK_BANK_SIZE
        mask = self.M[m_idx]

        row = base_row * mask  # elementwise ±1 preserves sparsity
        denom = max(self.R_abs_sums[stride][k], 1e-8)
        val = float(np.dot(row, x_scaled)) / denom

        # coefficients per gate class
        if gate_class == "pre":
            coeff = self.c_pre
        elif gate_class == "post":
            coeff = self.c_post
        elif gate_class == "A":
            coeff = self.c_A
        else:
            coeff = self.c_B

        # stride multiplier
        coeff *= self.STRIDE_MULTS[stride]

        theta = np.clip(coeff * val, -self.THETA_CAP_GLOBAL, self.THETA_CAP_GLOBAL)
        return float(theta)

    def _echo_A_CZ(self, l: int, stride: int, x_scaled: np.ndarray) -> None:
        """CZ echo shell with RX echoes; stride-shifted, windowed pairs."""
        # shift alternates with layer to cover complementary pairs
        start = (l % 2) * stride
        step = 2 * stride
        for q0 in range(start, start + self.n_qubits, step):
            q = q0 % self.n_qubits
            t = (q + stride) % self.n_qubits
            thA = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="A", stride=stride) * self.layer_amp[l]
            qml.RX(phi=thA, wires=q)
            qml.RX(phi=-thA, wires=t)
            qml.CZ(wires=[q, t])
            qml.RX(phi=-thA, wires=q)
            qml.RX(phi=thA, wires=t)
            qml.CZ(wires=[q, t])

    def _echo_B_CNOT(self, l: int, stride: int, x_scaled: np.ndarray) -> None:
        """CNOT ladder echo shell with target RY echoes; stride-shifted windows."""
        start = ((l + 1) % 2) * stride
        step = 2 * stride
        for q0 in range(start, start + self.n_qubits, step):
            q = q0 % self.n_qubits
            t = (q + stride) % self.n_qubits
            thB = self._theta(x_scaled=x_scaled, l=l, q=q, gate_class="B", stride=stride) * self.layer_amp[l]
            qml.RY(phi=thB, wires=t)
            qml.CNOT(wires=[q, t])
            qml.RY(phi=-thB, wires=t)

    @staticmethod
    def _build_rows_by_stride(d: int, strides: Tuple[int, ...]) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """Build stride-specific triad finite-difference rows and L1 norms.
        For each stride s, create exactly d rows using cyclic offsets with coprime step.
        """
        R_by_s: Dict[int, np.ndarray] = {}
        R_abs_sums: Dict[int, np.ndarray] = {}
        for s in strides:
            rows: List[np.ndarray] = []
            step = 7  # coprime to 80
            for r in range(d):
                o = (r * step) % d
                v = np.zeros(d, dtype=float)
                idxs = [o % d, (o + s) % d, (o + 2 * s) % d]
                coeffs = [1.0, -2.0, 1.0]
                for ii, cc in zip(idxs, coeffs):
                    v[ii] += cc
                n = np.linalg.norm(v)
                if n > 0:
                    v = v / n
                rows.append(v)
            R_s = np.stack(rows, axis=0)
            R_by_s[s] = R_s
            R_abs_sums[s] = np.sum(np.abs(R_s), axis=1)
        return R_by_s, R_abs_sums

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]], dtype=float)
        H2 = ABShiftAmpStrideRMK99FeatureMap._hadamard(n // 2)
        top = np.concatenate([H2, H2], axis=1)
        bottom = np.concatenate([H2, -H2], axis=1)
        return np.concatenate([top, bottom], axis=0)

    def _build_mask_bank(self, bank_size: int, d: int) -> np.ndarray:
        """Build ±1 mask bank from Hadamard, cropped to first d columns."""
        H = self._hadamard(bank_size)
        M = H[:, :d]
        # Ensure strictly ±1 (already), cast to float
        return M.astype(float)

    @staticmethod
    def _coprimes_upto(n: int) -> List[int]:
        cps = []
        for k in range(1, n):
            if np.gcd(k, n) == 1:
                cps.append(k)
        return cps

    def _layer_index_params(self, depth: int, mod: int, stride: int) -> Tuple[List[int], List[int]]:
        """Create (a_l, b_l) for each layer with a_l coprime to mod; include stride-dependent variation."""
        cop = self._coprimes_upto(mod)
        # pick a_l from coprimes with a stride-specific offset
        offset = {1: 1, 2: 3, 4: 5}[stride]
        a_list: List[int] = []
        b_list: List[int] = []
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
        for l in range(depth):
            a_list.append(cop[(offset + 2 * l) % len(cop)])
            b_val = (primes[(l + offset) % len(primes)] * (l + 1) * (stride + 1)) % mod
            b_list.append(b_val)
        return a_list, b_list
