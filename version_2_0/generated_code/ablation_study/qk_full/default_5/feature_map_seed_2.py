import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple


class GGCAMFeatureMap(BaseFeatureMap):
    """Graph‑Gradient Convolutional Angle Map (GGCAM).

    Linear angle encodings of raw and graph-gradient filtered features with
    local entangling windows and inter-layer permutations.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of reuploading layers. Defaults to 4.
        window_size (int, optional): size of entangling windows. Defaults to 5.
        window_stride (int, optional): stride between window starts within a layer. Defaults to 2.
        perm_stride (int, optional): cyclic permutation stride applied between layers. Defaults to 3.
        alpha_raw (float, optional): scale of RY raw upload angles. Defaults to 2*pi.
        alpha_grad (float, optional): scale of RZ gradient upload angles. Defaults to pi.
        use_expander (bool, optional): add long-range CZ chords each layer. Defaults to True.
        seed (Optional[int], optional): RNG seed for reproducibility. Defaults to 23.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        window_size: int = 5,
        window_stride: int = 2,
        perm_stride: int = 3,
        alpha_raw: float = 2 * np.pi,
        alpha_grad: float = np.pi,
        use_expander: bool = True,
        seed: Optional[int] = 23,
    ) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.window_size: int = max(2, int(window_size))
        self.window_stride: int = max(1, int(window_stride))
        self.perm_stride: int = int(perm_stride)
        self.alpha_raw: float = float(alpha_raw)
        self.alpha_grad: float = float(alpha_grad)
        self.use_expander: bool = bool(use_expander)
        self.seed: Optional[int] = seed

        # internal state (built lazily when input dimension is known)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)
        self._input_dim: Optional[int] = None
        self._W_list: List[np.ndarray] = []           # raw upload projections, per layer (n x d)
        self._A_dir_lists: List[List[np.ndarray]] = []  # per layer list of direction mats (each n x d)
        self._layer_scales_raw: Optional[np.ndarray] = None
        self._layer_scales_grad: Optional[np.ndarray] = None

    # ---- helpers to build graph operators and projections ----
    def _circulant_from_kernel(self, d: int, kernel: List[Tuple[int, float]]) -> np.ndarray:
        """Build a dxd circulant matrix from a sparse kernel.
        kernel: list of (offset, weight) with offsets relative to i (mod d).
        """
        M = np.zeros((d, d), dtype=float)
        for i in range(d):
            for off, wt in kernel:
                j = (i + off) % d
                M[i, j] += wt
        return M

    def _normalize_rows_l1(self, M: np.ndarray) -> np.ndarray:
        R = M.copy()
        s = np.sum(np.abs(R), axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        R /= s
        return R

    def _build_raw_projection(self, d: int, offset: int) -> np.ndarray:
        """Build W^{(l)} (n x d) with local-triad sampling and random signs; row L1-norm = 1."""
        n = self.n_qubits
        stride = max(1, d // max(1, n))
        W = np.zeros((n, d), dtype=float)
        for q in range(n):
            center = (offset + q * stride) % d
            left = (center - 1) % d
            right = (center + 1) % d
            # base triad weights
            weights = np.array([0.6, 0.2, 0.2])
            # random sign to diversify layers/qubits
            sign = self._rng.choice([-1.0, 1.0])
            W[q, center] += sign * weights[0]
            W[q, left] += sign * weights[1]
            W[q, right] += sign * weights[2]
        return self._normalize_rows_l1(W)

    def _build_gradient_blocks(self, d: int, offset: int) -> List[np.ndarray]:
        """Build A_{dir}^{(l)} for multiple directions as row-subsets of graph operators.
        Returns list of (n x d) matrices for directions: [D1, Laplacian, Smoothed-Gradient]."""
        # Graph operators on a ring over d features
        # D1: forward difference y_i = x_{i+1} - x_i
        D1 = self._circulant_from_kernel(d=d, kernel=[(1, 1.0), (0, -1.0)])
        # Laplacian: y_i = x_{i-1} - 2 x_i + x_{i+1}
        L2 = self._circulant_from_kernel(d=d, kernel=[(-1, 1.0), (0, -2.0), (1, 1.0)])
        # Smoothed gradient: S * D1 with S a 3-tap smoother
        S = self._circulant_from_kernel(d=d, kernel=[(-1, 0.25), (0, 0.5), (1, 0.25)])
        SD1 = S @ D1

        ops = [D1, L2, SD1]

        n = self.n_qubits
        stride = max(1, d // max(1, n))
        rows = [np.zeros((n, d), dtype=float) for _ in ops]
        for q in range(n):
            r = (offset + q * stride) % d
            for i, Op in enumerate(ops):
                rows[i][q, :] = Op[r, :]
        # L1 normalize rows to maintain stable angle scales
        rows = [self._normalize_rows_l1(A) for A in rows]
        return rows

    def _prepare_if_needed(self, x: np.ndarray) -> None:
        d = int(x.shape[0])
        if self._input_dim == d and self._W_list and self._A_dir_lists:
            return
        self._input_dim = d

        # per-layer frequency diversification
        self._layer_scales_raw = 1.0 + 0.25 * np.arange(self.layers, dtype=float)  # 1.00,1.25,...
        self._layer_scales_grad = 1.0 + 0.25 * np.arange(self.layers, dtype=float)

        # rebuild projections deterministically
        self._rng = np.random.default_rng(self.seed)
        self._W_list = []
        self._A_dir_lists = []
        # layer-specific offset to cover the feature ring
        for l in range(self.layers):
            offset = (l * 3) % d  # fixed layer shift across the ring of features
            W_l = self._build_raw_projection(d=d, offset=offset)
            A_dirs_l = self._build_gradient_blocks(d=d, offset=offset)
            self._W_list.append(W_l)
            self._A_dir_lists.append(A_dirs_l)

    # ---- entanglers and permutations ----
    def _collect_window_pairs(self, order: List[int], start: int, wsize: int) -> List[Tuple[int, int]]:
        n = len(order)
        window = [order[(start + t) % n] for t in range(wsize)]
        pairs = []
        for i in range(wsize):
            for j in range(i + 1, wsize):
                a, b = window[i], window[j]
                if a != b:
                    pairs.append((min(a, b), max(a, b)))
        return pairs

    def _entangler_local(self, order: List[int], layer_index: int) -> None:
        n = len(order)
        if n <= 1:
            return
        wsize = min(self.window_size, n)
        start0 = (layer_index * 1) % n  # layer-dependent shift to vary neighborhoods
        seen = set()
        # overlapping windows across the ring
        m = 0
        while m * self.window_stride < n:
            start = (start0 + m * self.window_stride) % n
            for p in self._collect_window_pairs(order=order, start=start, wsize=wsize):
                if p not in seen:
                    qml.CZ(wires=[p[0], p[1]])
                    seen.add(p)
            m += 1
        # optional expander chords
        if self.use_expander and n >= 4:
            for i in range(n // 2):
                a = order[i]
                b = order[(i + n // 2) % n]
                p = (min(a, b), max(a, b))
                if p not in seen:
                    qml.CZ(wires=[p[0], p[1]])
                    seen.add(p)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the GGCAM feature map.

        Args:
            x (np.ndarray): input data shape is (d,), values in [0, 1].
        """
        self._prepare_if_needed(x=x)

        # logical wire ordering (permuted between layers)
        order = list(range(self.n_qubits))

        for l in range(self.layers):
            # 1) Local entanglement (acts first in the layer)
            self._entangler_local(order=order, layer_index=l)

            # 2) Raw upload via RY with layer-specific scaling
            theta_raw = float(self.alpha_raw) * float(self._layer_scales_raw[l]) * (self._W_list[l] @ x)
            for q, w in enumerate(order):
                qml.RY(phi=float(theta_raw[q]), wires=w)

            # 3) Gradient uploads via RZ for multiple directions
            A_dirs = self._A_dir_lists[l]
            for A in A_dirs:
                theta_dir = float(self.alpha_grad) * float(self._layer_scales_grad[l]) * (A @ x)
                for q, w in enumerate(order):
                    qml.RZ(phi=float(theta_dir[q]), wires=w)

            # 4) Fixed permutation between layers (cyclic rotation of the wire order)
            k = self.perm_stride % self.n_qubits if self.n_qubits > 0 else 0
            if k:
                order = order[k:] + order[:k]
