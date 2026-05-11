import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, Tuple, List
import pennylane as qml


class IDAX2AxisProPolarCanonicalScalableFeatureMap(BaseFeatureMap):
    """IDAX‑2Axis‑ProPolar‑Canonical‑Scalable feature map.

    Scalable two-axis (RY/RZ) linear encoding with spectral pre-mixing (DCT-II),
    deterministic sign masks (Rudin–Shapiro) and ring ZZ entanglers. Angles are
    bounded for stability. The design is independent of the number of qubits and
    automatically selects the number of layers needed to embed all 80 features
    using 2 axes per qubit per layer.

    Args:
        n_qubits (int): number of qubits.
        n_layers (Optional[int], optional): number of layers. If None, set to
            ceil(80 / (2 * n_qubits)) so the full feature vector is embedded.
        s_y (float, optional): scale factor for RY encodings.
        s_z (float, optional): scale factor for RZ encodings.
        entangling_angle (float, optional): base ZZ entangling angle per layer.
        max_angle (float, optional): hard clamp for any single-qubit rotation angle.
        mask_seed (int, optional): deterministic seed to phase/sign-mask the axes.

    Notes:
        - Input x must be a NumPy array of shape (80,) with values in [0, 1].
        - No measurements are included; use classical shadows externally to estimate
          kernels and related quantities.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: Optional[int] = None,
        s_y: float = 1.1,
        s_z: float = 0.9,
        entangling_angle: float = 0.9,
        max_angle: float = 1.5,
        mask_seed: int = 37631,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.feature_dim: int = 80  # fixed by dataset

        # determine depth to cover all features with 2 axes per qubit per layer
        if n_layers is None:
            capacity_per_layer = 2 * max(1, n_qubits)
            n_layers = int(math.ceil(self.feature_dim / capacity_per_layer))
        self.n_layers: int = max(1, int(n_layers))

        # encoding scales and stability bounds
        self.s_y: float = float(s_y)
        self.s_z: float = float(s_z)
        self.entangling_angle: float = float(entangling_angle)
        self.max_angle: float = float(max_angle)

        # deterministic mask seed
        self.mask_seed: int = int(mask_seed)

        # fixed design constants (kept internal to keep __init__ minimal)
        self._spectral_gamma: float = 0.5  # spectral decay for DCT weights
        self._pro_polar_angle: float = 0.15  # small frame rotation per layer (ProPolar)

        # precompute static structures
        self._ring_edges: List[Tuple[int, int]] = [
            (q, (q + 1) % self.n_qubits) for q in range(self.n_qubits)
        ]
        self._slot_of_feature: List[Tuple[int, int, int]] = self._build_feature_schedule()
        self._mask_signs: np.ndarray = self._build_mask_signs()
        self._dct_weights: np.ndarray = self._build_spectral_weights()

    # -------------------- helpers --------------------

    def _build_feature_schedule(self) -> List[Tuple[int, int, int]]:
        """Assign each of the 80 features to a tuple (layer, qubit, axis),
        where axis=0 -> RY, axis=1 -> RZ. Packing order is layer-major, then qubit, then axis.
        """
        mapping: List[Tuple[int, int, int]] = []
        L = self.n_layers
        n = self.n_qubits
        # total available slots
        capacity = 2 * n * L
        count = 0
        for l in range(L):
            for q in range(n):
                for axis in (0, 1):  # 0: Y, 1: Z
                    if count < self.feature_dim:
                        mapping.append((l, q, axis))
                        count += 1
        # If feature_dim < capacity, mapping just covers first feature_dim
        return mapping

    def _build_mask_signs(self) -> np.ndarray:
        """Deterministic ±1 masks using a seeded shift of the Rudin–Shapiro sequence.
        Shape: (n_layers, n_qubits, 2)."""
        L = self.n_layers
        n = self.n_qubits
        total = L * n * 2
        rs = self._rudin_shapiro(total)
        # apply a simple seed-based shift and optional global flip
        if total > 0:
            shift = self.mask_seed % total
            rs = np.roll(rs, shift)
            if (self.mask_seed >> 1) & 1:
                rs = -rs
        masks = rs.reshape(L, n, 2).astype(float)
        return masks

    @staticmethod
    def _rudin_shapiro(length: int) -> np.ndarray:
        """Generate the first 'length' values of the Rudin–Shapiro sequence in {+1, -1}.
        r(n) = (-1)^{# of (overlapping) '11' pairs in binary expansion of n}.
        """
        out = np.ones(length, dtype=int)
        for n in range(length):
            b = n
            prev = 0
            cnt = 0
            while b:
                bit = b & 1
                if bit & prev:
                    cnt += 1
                prev = bit
                b >>= 1
            out[n] = 1 if (cnt % 2 == 0) else -1
        return out

    def _build_spectral_weights(self) -> np.ndarray:
        """Monotone-decay weights for DCT coefficients, emphasizing low frequencies."""
        k = np.arange(self.feature_dim, dtype=float)
        w = 1.0 / np.sqrt(1.0 + self._spectral_gamma * k)
        w[0] = 1.0
        return w

    @staticmethod
    def _dct_ii(x: np.ndarray) -> np.ndarray:
        """DCT-II (orthonormal up to a constant), implemented with O(N^2) cosine matrix.
        Suitable for N=80.
        """
        N = x.shape[0]
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        # cos(pi/N * (n + 0.5) * k)
        M = np.cos((math.pi / N) * (n + 0.5) * k)
        X = M @ x.astype(float)
        return X

    @staticmethod
    def _clamp(vals: np.ndarray, bound: float) -> np.ndarray:
        if bound <= 0:
            return vals
        return np.clip(vals, -bound, bound)

    def _layer_scale(self, layer: int) -> float:
        """Mild decay of entangling strength across layers to aid stability."""
        if self.n_layers <= 1:
            return 1.0
        t = layer / (self.n_layers - 1)
        return 1.0 - 0.35 * t  # linear ramp-down

    # -------------------- feature map --------------------

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # 1) Preprocess features: center, spectral mix (DCT-II), and weight
        assert x is not None, "Input sample x must not be None."
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.feature_dim:
            raise ValueError(f"x must have shape ({self.feature_dim},), got {x.shape}.")

        x_center = x - 0.5  # center to zero mean range ~ [-0.5, 0.5]
        coeffs = self._dct_ii(x_center)
        coeffs = coeffs * self._dct_weights
        # normalize to control dynamic range, then scales s_y/s_z and clamp later
        max_abs = float(np.max(np.abs(coeffs))) if np.any(coeffs) else 1.0
        coeffs = coeffs / (max_abs + 1e-12)

        # 2) Aggregate per-layer, per-qubit angles for RY and RZ
        L = self.n_layers
        n = self.n_qubits
        ang_y = np.zeros((L, n), dtype=float)
        ang_z = np.zeros((L, n), dtype=float)

        for feat_idx, (l, q, axis) in enumerate(self._slot_of_feature):
            c = coeffs[feat_idx]
            m = self._mask_signs[l, q, axis]
            if axis == 0:  # RY axis
                ang_y[l, q] += self.s_y * (m * c)
            else:  # RZ axis
                ang_z[l, q] += self.s_z * (m * c)

        # final per-layer frame rotation (ProPolar) and angle clamps
        ang_y = self._clamp(ang_y, self.max_angle)
        ang_z = self._clamp(ang_z, self.max_angle)

        # 3) Build circuit: frame rotation -> RY/RZ encodings -> ZZ ring entanglers
        for l in range(L):
            frame = ((-1) ** l) * self._pro_polar_angle
            for q in range(n):
                # small frame rotation (helps polarization control)
                qml.RX(phi=frame, wires=q)
                # two-axis data encodings
                if ang_y[l, q] != 0.0:
                    qml.RY(phi=float(ang_y[l, q]), wires=q)
                if ang_z[l, q] != 0.0:
                    qml.RZ(phi=float(ang_z[l, q]), wires=q)

            # ZZ ring entangling layer with mild layer-dependent decay
            theta_l = self.entangling_angle * self._layer_scale(l)
            if abs(theta_l) > 0.0:
                for (qa, qb) in self._ring_edges:
                    qml.IsingZZ(phi=float(theta_l), wires=[qa, qb])
