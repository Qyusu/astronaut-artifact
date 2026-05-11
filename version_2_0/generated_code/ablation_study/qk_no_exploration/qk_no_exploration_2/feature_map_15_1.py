import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple, Optional


class TriAxisEPEv16CalTileQuantEq(BaseFeatureMap):
    """TriAxis‑EPE v16‑CalTile‑QuantEq (robustified v3: sample‑aware & operational).

    Design summary (runtime):
    - Linear-in-x encoding using three rotation axes (X, Y, Z) per qubit.
    - Two frequency components per axis (default: 16, 8) with deterministic trigonometric mixers.
    - Per-axis, per-frequency pooled normalizers approximate robust p* scaling using only bounds x in [0,1].
    - Entangling layers via IsingZZ gates with angles linear in x (sum of Z-coordinates on endpoints).
    - All coefficients frozen and non-trainable; scalable to any number of qubits and feature count.

    Args:
        n_qubits (int): number of qubits.
        depth (int, optional): number of encoding/entangling repetitions. Defaults to 3.
        alpha_singles (float, optional): global scale for single-qubit rotations. Defaults to 0.8.
        alpha_zz (float, optional): global scale for ZZ entanglers. Defaults to 0.6.
        freq_list (Tuple[int, ...], optional): frequency components per axis. Defaults to (16, 8).
        pooling_lambda (float, optional): pooling weight toward global normalizer (robustness). Defaults to 0.6.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        alpha_singles: float = 0.8,
        alpha_zz: float = 0.6,
        freq_list: Tuple[int, ...] = (16, 8),
        pooling_lambda: float = 0.6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.alpha_singles: float = float(alpha_singles)
        self.alpha_zz: float = float(alpha_zz)
        self.freq_list: Tuple[int, ...] = tuple(freq_list)
        self.pooling_lambda: float = float(pooling_lambda)

        # fixed design constants (non-essential, not exposed)
        self._axes: Tuple[str, str, str] = ("X", "Y", "Z")
        self._axis_phase: Dict[str, float] = {"X": 0.0, "Y": np.pi / 2.0, "Z": np.pi / 4.0}
        self._p_use_default: float = 0.95  # conservative tail quantile surrogate
        self._eps_den: float = 1e-6

        # lazy-init containers, built on first call when feature dimension is known
        self._prepared_dim: Optional[int] = None
        self._weights: Dict[Tuple[str, int], np.ndarray] = {}  # (axis, freq) -> (n_qubits, d)
        self._denoms: Dict[Tuple[str, int], np.ndarray] = {}   # (axis, freq) -> (n_qubits,)

    def _prepare_mixing(self, d: int) -> None:
        """Build deterministic mixers (weights) and pooled normalizers for given feature dimension.

        Weights: trigonometric dictionary, frozen by (axis, frequency) and (i,k) indices.
        Normalizers: pooled L1-based surrogate for robust p* scaling with lambda pooling.
        """
        if self._prepared_dim == d:
            return

        self._weights.clear()
        self._denoms.clear()

        L = d + self.n_qubits + 1  # period base for smooth mixing
        k_idx = np.arange(1, d + 1, dtype=float)
        for axis in self._axes:
            phase = self._axis_phase[axis]
            for f in self.freq_list:
                W = np.zeros((self.n_qubits, d), dtype=float)
                for i in range(self.n_qubits):
                    i1 = float(i + 1)
                    arg = 2.0 * np.pi * float(f) * (i1 * k_idx) / float(L) + phase
                    if axis in ("X", "Z"):
                        row = np.sin(arg)
                    else:  # "Y"
                        row = np.cos(arg)
                    W[i, :] = row
                # L1-based local quantile surrogate and pooled denominator
                local_q = self._p_use_default * np.sum(np.abs(W), axis=1)
                global_q = float(np.mean(local_q))
                denom = (1.0 - self.pooling_lambda) * local_q + self.pooling_lambda * global_q
                denom = np.maximum(denom, self._eps_den)

                self._weights[(axis, f)] = W
                self._denoms[(axis, f)] = denom

        self._prepared_dim = d

    def _singles_coords(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute per-axis standardized coordinates s^B_i(x) using pooled normalizers.

        Returns a dict mapping axis -> shape (n_qubits,) arrays.
        """
        d = x.shape[0]
        self._prepare_mixing(d)

        # Per-term gain so that the aggregate across axes and freqs targets ~pi/4 scale
        n_terms = len(self._axes) * len(self.freq_list)
        base_gain = (np.pi / 4.0) / float(n_terms)

        coords: Dict[str, np.ndarray] = {axis: np.zeros(self.n_qubits, dtype=float) for axis in self._axes}
        for axis in self._axes:
            acc = np.zeros(self.n_qubits, dtype=float)
            for f in self.freq_list:
                W = self._weights[(axis, f)]  # (nq, d)
                denom = self._denoms[(axis, f)]  # (nq,)
                s = (W @ x) / denom  # linear in x
                acc = acc + base_gain * s
            coords[axis] = acc
        return coords

    def _apply_layer(self, coords: Dict[str, np.ndarray], layer_index: int) -> None:
        """Apply one TriAxis-EPE layer: RX/RY/RZ then ZZ on a strided ring.

        Angles remain linear functions of x via coords.
        """
        # Single-qubit Euler angles (linear in x)
        theta_x = self.alpha_singles * coords["X"]
        theta_y = self.alpha_singles * coords["Y"]
        theta_z = self.alpha_singles * coords["Z"]

        for q in range(self.n_qubits):
            qml.RX(phi=theta_x[q], wires=q)
            qml.RY(phi=theta_y[q], wires=q)
            qml.RZ(phi=theta_z[q], wires=q)

        # Entanglers on a strided ring pattern (stride varies by layer)
        stride = (layer_index % max(1, self.n_qubits - 1)) + 1
        zcoord = coords["Z"]
        for q in range(self.n_qubits):
            r = (q + stride) % self.n_qubits
            theta_zz = self.alpha_zz * (zcoord[q] + zcoord[r])  # linear in x
            qml.IsingZZ(phi=theta_zz, wires=[q, r])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,). Values expected in [0.0, 1.0].
        """
        # Ensure correct shape and dtype
        x = np.asarray(x, dtype=float).reshape(-1)

        # Compute standardized coordinates per axis (frozen weights and pooled normalizers)
        coords = self._singles_coords(x)

        # Apply depth-many layers
        for t in range(self.depth):
            self._apply_layer(coords=coords, layer_index=t)
