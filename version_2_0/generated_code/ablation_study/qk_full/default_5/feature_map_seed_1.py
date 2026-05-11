import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class QFTLiReKFeatureMap(BaseFeatureMap):
    """QFT‑Twirled Linear Reuploading Kernel (QFT‑LiReK).

    A depth-L feature map that linearly encodes inputs via RX/RZ on each qubit,
    twirled by global QFT/adjoint layers and mixed by a fixed CZ entangler.
    The linear encodings use fixed, full-row-rank random projections with
    normalized rows to keep angle ranges controlled.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of reuploading layers. Defaults to 3.
        fan_in (int, optional): nonzero entries per projection row. Controls encoding density. Defaults to 12.
        entangler (str, optional): 'ring' or 'expander' CZ pattern. Defaults to 'expander'.
        alpha (float, optional): global angle scale multiplier. Defaults to 2*pi.
        seed (Optional[int], optional): RNG seed for reproducibility. Defaults to 13.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        fan_in: int = 12,
        entangler: str = "expander",
        alpha: float = 2 * np.pi,
        seed: Optional[int] = 13,
    ) -> None:
        super().__init__(platform=PENNYLANE_PLATFORM, n_qubits=n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.fan_in: int = max(1, int(fan_in))
        self.entangler: str = entangler if entangler in {"ring", "expander"} else "expander"
        self.alpha: float = float(alpha)
        self.seed: Optional[int] = seed

        # internal state (built on first call when input dimension is known)
        self._rng: np.random.Generator = np.random.default_rng(self.seed)
        self._input_dim: Optional[int] = None
        self._layer_scales: Optional[np.ndarray] = None
        self._Wz_list: List[np.ndarray] = []  # each is (n_qubits, d)
        self._Wx_list: List[np.ndarray] = []  # each is (n_qubits, d)

    def _build_projection(self, d: int) -> np.ndarray:
        """Create a single (n_qubits x d) sparse ±1/k random projection with L1-normalized rows.

        Each row selects "fan_in" features (or all if d < fan_in), assigns random ±1,
        and normalizes by fan_in to keep |w|_1 = 1.
        """
        n = self.n_qubits
        k = min(self.fan_in, d)
        W = np.zeros((n, d), dtype=float)

        # Layer-level permutation to diversify coverage across rows
        perm = self._rng.permutation(d)
        for q in range(n):
            start = (q * k) % d
            idxs = perm[start : start + k]
            if idxs.shape[0] < k:  # handle wrap-around
                idxs = np.concatenate([idxs, perm[: k - idxs.shape[0]]])
            signs = self._rng.choice([-1.0, 1.0], size=k)
            W[q, idxs] = signs / float(k)
        return W

    def _prepare_if_needed(self, x: np.ndarray) -> None:
        """Prepare projections and layer scales when input dimension changes or at first call."""
        d = int(x.shape[0])
        if (self._input_dim is not None) and (self._input_dim == d) and self._Wz_list and self._Wx_list:
            return

        self._input_dim = d
        # Frequency scaling across layers: 1, 2, ..., L
        self._layer_scales = np.arange(1, self.layers + 1, dtype=float)

        # Rebuild projections deterministically from seed
        self._rng = np.random.default_rng(self.seed)
        self._Wz_list = []
        self._Wx_list = []
        for _ in range(self.layers):
            Wz = self._build_projection(d=d)
            Wx = self._build_projection(d=d)
            self._Wz_list.append(Wz)
            self._Wx_list.append(Wx)

    def _entangler_layer(self, wires: List[int]) -> None:
        """Apply a fixed CZ entangler. 'ring' uses nearest-neighbor; 'expander' adds long chords."""
        n = len(wires)
        if n <= 1:
            return
        # Ring CZ
        for i in range(n):
            qml.CZ(wires=[wires[i], wires[(i + 1) % n]])
        if self.entangler == "expander" and n >= 4:
            # Add antipodal chords (for even n) or near-antipodal (for odd n)
            step = n // 2
            used = set()
            for i in range(n):
                j = (i + step) % n
                a, b = sorted((i, j))
                if a != b and (a, b) not in used:
                    qml.CZ(wires=[wires[a], wires[b]])
                    used.add((a, b))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the QFT‑LiReK feature map.
        The input data is a sample of MNIST image data decomposed into features by PCA.

        Args:
            x (np.ndarray): input data shape is (d,), values in [0, 1].
        """
        # Prepare projections and layer schedule on first call or when dimension changes
        self._prepare_if_needed(x=x)

        wires = list(range(self.n_qubits))

        # Initial Hadamards to spread amplitude
        for w in wires:
            qml.Hadamard(wires=w)

        # Reuploading layers
        for l in range(self.layers):
            scale = float(self._layer_scales[l])

            # Linear RZ encoding
            thetas_z = self.alpha * scale * (self._Wz_list[l] @ x)
            for q, w in enumerate(wires):
                qml.RZ(phi=float(thetas_z[q]), wires=w)

            # QFT twirl around RX
            qml.QFT(wires=wires)

            # Linear RX encoding
            thetas_x = self.alpha * scale * (self._Wx_list[l] @ x)
            for q, w in enumerate(wires):
                qml.RX(phi=float(thetas_x[q]), wires=w)

            qml.adjoint(qml.QFT)(wires=wires)

            # Fixed entangler
            self._entangler_layer(wires=wires)
