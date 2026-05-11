import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class HOPQFECanonicalV2FeatureMap(BaseFeatureMap):
    """HOP-QFE-Canonical v2: Canonical DCT-mixed Hadamard-Orthogonal Spread with Truncated QFT-Style Entanglers.

    Qubit-agnostic feature map using:
      - Orthonormal DCT-II mixing over 80 features.
      - Linear, non-trainable angle encoding per qubit (RZ then RX) with global scale s and frequency alpha.
      - Per-layer Hadamard spread followed by truncated QFT-style controlled-phase entanglers up to distance k_max.
      - Deterministic multi-layer permutation of feature-to-qubit pairing via a fixed stride.

    Args:
        n_qubits (int): Number of qubits.
        layers (int): Number of encoding+entangler layers (L_layers). Default is 2.
        k_max (Optional[int]): Max entangler distance (QFT-style). If None, set to min(3, n_qubits-1).
        alpha (float): Frequency coefficient for angle encoding. Default is 1.0.
        s (Optional[float]): Global scale for angles. If None, set to min(0.05, 1.0/(8*alpha*np.sqrt(80))). Default None.
        pair_stride (int): Deterministic stride for layer-wise feature pairing permutation. Default is 13.
        cp_scale (float): Multiplicative scale for controlled-phase angles. Default is 1.0.
    """

    # Fixed constants
    _N_FEATURES: int = 80
    _TAU: float = 2.0 * np.pi

    def __init__(
        self,
        n_qubits: int,
        layers: int = 2,
        k_max: Optional[int] = None,
        alpha: float = 1.0,
        s: Optional[float] = None,
        pair_stride: int = 13,
        cp_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = int(max(1, layers))
        self.alpha: float = float(alpha)
        self.cp_scale: float = float(cp_scale)
        self.n_features: int = self._N_FEATURES

        if k_max is None:
            self.k_max: int = int(max(0, min(3, self.n_qubits - 1)))
        else:
            self.k_max = int(max(0, min(int(k_max), self.n_qubits - 1)))

        # Global scale selection (safe-but-expressive default)
        if s is None:
            s_default = min(0.05, 1.0 / (8.0 * max(1e-12, self.alpha) * np.sqrt(self._N_FEATURES)))
            self.s: float = float(s_default)
        else:
            self.s = float(s)

        # Deterministic pairing stride
        self.pair_stride: int = int(abs(pair_stride)) if int(abs(pair_stride)) > 0 else 13

        # Precompute orthonormal DCT-II mixing matrix (80x80)
        self._Hmix: np.ndarray = self._dct2_orthonormal(self._N_FEATURES)

        # Precompute feature index assignments for each (layer, qubit)
        self._assign_idx: np.ndarray = self._precompute_assignments(
            n_qubits=self.n_qubits,
            n_features=self.n_features,
            layers=self.layers,
            stride=self.pair_stride,
        )

    def _dct2_orthonormal(self, D: int) -> np.ndarray:
        # Orthonormal DCT-II matrix H of shape (D, D)
        n = np.arange(D, dtype=float)[None, :]
        k = np.arange(D, dtype=float)[:, None]
        H = np.sqrt(2.0 / D) * np.cos((np.pi / D) * (n + 0.5) * k)
        H[0, :] = np.sqrt(1.0 / D)
        return H.astype(float)

    def _precompute_assignments(
        self, n_qubits: int, n_features: int, layers: int, stride: int
    ) -> np.ndarray:
        # Returns array of shape (layers, n_qubits, 2) with 0-based feature indices per qubit
        idx = np.zeros((layers, n_qubits, 2), dtype=int)
        for l in range(layers):
            shift = (l * stride) % n_features
            base = 2 * n_qubits * l
            for q in range(n_qubits):
                i = (base + 2 * q + shift) % n_features
                j = (i + 1) % n_features
                idx[l, q, 0] = i
                idx[l, q, 1] = j
        return idx

    def _entangler_truncated_qft(self) -> None:
        # Per-layer Hadamard spread followed by truncated QFT-style CPs up to k_max.
        n = self.n_qubits
        # Hadamard on all qubits
        for q in range(n):
            qml.Hadamard(wires=q)
        # Controlled phases with range-limited distances
        if self.k_max <= 0 or n <= 1:
            return
        for d in range(1, min(self.k_max, n - 1) + 1):
            phi = self.cp_scale * (np.pi / (2 ** d))
            for q in range(n):
                t = (q + d) % n
                qml.ControlledPhaseShift(phi=phi, wires=[q, t])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the HOP-QFE-Canonical v2 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,). Values should be in [0.0, 1.0].
        """
        if x is None:
            raise ValueError("Input x must be provided.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(f"Expected x to have shape ({self.n_features},), got {x.shape}.")

        # Orthonormal DCT-II mixing
        y = self._Hmix @ x  # shape (80,)

        # Initial Hadamard spread (canonical rightmost H^{\otimes N})
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        # Layered local encoding + truncated QFT-style entanglers
        for l in range(self.layers):
            # Local, linear, non-trainable rotations per qubit: RZ then RX
            for q in range(self.n_qubits):
                i_idx = int(self._assign_idx[l, q, 0])
                j_idx = int(self._assign_idx[l, q, 1])
                theta_z = self._TAU * self.alpha * self.s * float(y[i_idx])
                theta_x = self._TAU * self.alpha * self.s * float(y[j_idx])
                qml.RZ(phi=theta_z, wires=q)
                qml.RX(phi=theta_x, wires=q)

            # Truncated QFT-style entangler for this layer
            self._entangler_truncated_qft()
