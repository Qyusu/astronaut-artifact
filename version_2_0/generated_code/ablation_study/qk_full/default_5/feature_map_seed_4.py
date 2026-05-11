import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple


class CCZWeaveLCFeatureMap(BaseFeatureMap):
    """CCZ‑Weave with Linear Angle Carriers (CCZ‑Weave‑LC).

    Layers apply linear RY/RZ uploads, a CCZ weave over disjoint triples,
    and a fixed wire permutation between layers to diversify triple groupings.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of reuploading layers. Defaults to 5.
        fan_in (int, optional): nonzero features per projection row. Defaults to 12.
        perm_stride (int, optional): cyclic wire rotation applied between layers. Defaults to 3.
        triple_shift (int, optional): starting index shift for triple grouping per layer. Defaults to 2.
        alpha_y (float, optional): scale for RY upload angles. Defaults to 2*np.pi.
        alpha_z (float, optional): scale for RZ upload angles. Defaults to np.pi.
        seed (Optional[int], optional): RNG seed for reproducibility. Defaults to 7.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 5,
        fan_in: int = 12,
        perm_stride: int = 3,
        triple_shift: int = 2,
        alpha_y: float = 2 * np.pi,
        alpha_z: float = np.pi,
        seed: Optional[int] = 7,
    ) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.fan_in: int = max(1, int(fan_in))
        self.perm_stride: int = int(perm_stride)
        self.triple_shift: int = int(triple_shift)
        self.alpha_y: float = float(alpha_y)
        self.alpha_z: float = float(alpha_z)
        self.seed: Optional[int] = seed

        # internal state (initialized lazily when input dimension is known)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)
        self._input_dim: Optional[int] = None
        self._Wy_list: List[np.ndarray] = []  # (n x d) per layer
        self._Wz_list: List[np.ndarray] = []  # (n x d) per layer
        self._layer_scales: Optional[np.ndarray] = None  # frequency diversification per layer

    # ---- matrix builders ----
    def _normalize_rows_l1(self, M: np.ndarray) -> np.ndarray:
        R = M.copy()
        s = np.sum(np.abs(R), axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        R /= s
        return R

    def _build_sparse_projection(self, d: int, offset: int) -> np.ndarray:
        """Build an (n x d) sparse ±1/k projection with L1-normalized rows.
        Each row selects `fan_in` features from a layer-wise permutation with random signs.
        """
        n = self.n_qubits
        k = min(self.fan_in, d)
        W = np.zeros((n, d), dtype=float)
        perm = self._rng.permutation(d)
        for q in range(n):
            start = (offset + q * k) % d
            idx = perm[start : start + k]
            if idx.shape[0] < k:  # wrap-around
                idx = np.concatenate([idx, perm[: k - idx.shape[0]]])
            signs = self._rng.choice([-1.0, 1.0], size=k)
            W[q, idx] = signs / float(k)
        return self._normalize_rows_l1(W)

    def _prepare_if_needed(self, x: np.ndarray) -> None:
        d = int(x.shape[0])
        if self._input_dim == d and self._Wy_list and self._Wz_list and (self._layer_scales is not None):
            return
        self._input_dim = d
        # deterministic RNG rebuild
        self._rng = np.random.default_rng(self.seed)
        # gentle frequency scaling across layers
        self._layer_scales = 1.0 + 0.25 * np.arange(self.layers, dtype=float)
        # distinct projections per layer to schedule coverage
        self._Wy_list = []
        self._Wz_list = []
        for l in range(self.layers):
            off_y = (3 * l) % d
            off_z = (off_y + d // 2) % d
            Wy = self._build_sparse_projection(d=d, offset=off_y)
            Wz = self._build_sparse_projection(d=d, offset=off_z)
            self._Wy_list.append(Wy)
            self._Wz_list.append(Wz)

    # ---- CCZ weave helpers ----
    def _layer_triples(self, n: int, layer_index: int) -> List[Tuple[int, int, int]]:
        """Return a list of disjoint triples for this layer, starting from a shifted index."""
        if n < 3:
            return []
        start = (layer_index * self.triple_shift) % n
        triples: List[Tuple[int, int, int]] = []
        i = 0
        while True:
            a = (start + 3 * i + 0) % n
            b = (start + 3 * i + 1) % n
            c = (start + 3 * i + 2) % n
            # ensure distinct and within first n distinct indices
            if len({a, b, c}) < 3:
                break
            triples.append(tuple(sorted((a, b, c))))
            if (3 * (i + 1)) >= n:
                break
            i += 1
        # deduplicate in case of small n and wrap-around
        uniq = []
        seen = set()
        for t in triples:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
        return uniq

    def _apply_permutation(self, n: int) -> None:
        if n <= 1:
            return
        k = self.perm_stride % n
        if k == 0:
            return
        wires = list(range(n))
        new_order = wires[k:] + wires[:k]
        qml.Permute(permutation=new_order, wires=wires)

    # ---- circuit ----
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CCZ‑Weave‑LC feature map.

        Args:
            x (np.ndarray): input data shape is (d,), values in [0, 1].
        """
        self._prepare_if_needed(x=x)
        n = self.n_qubits
        wires = list(range(n))

        # Initial Hadamards
        for w in wires:
            qml.Hadamard(wires=w)

        # Layers
        for l in range(self.layers):
            scale = float(self._layer_scales[l])

            # Linear amplitude upload
            theta_y = self.alpha_y * scale * (self._Wy_list[l] @ x)
            for q, w in enumerate(wires):
                qml.RY(phi=float(theta_y[q]), wires=w)

            # CCZ weave over disjoint triples
            for (i, j, k) in self._layer_triples(n=n, layer_index=l):
                qml.CCZ(wires=[i, j, k])

            # Linear phase upload
            theta_z = self.alpha_z * scale * (self._Wz_list[l] @ x)
            for q, w in enumerate(wires):
                qml.RZ(phi=float(theta_z[q]), wires=w)

            # Fixed permutation between layers
            self._apply_permutation(n=n)
