import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List


class SOASFMFeatureMap(BaseFeatureMap):
    """SRHT-Orthogonal Axis-Shuffling Map (SOAS-FM).

    Uses SRHT projections per layer with balanced axis rotations (RX/RY/RZ),
    shallow Clifford mixers, sparse CZ expanders, and inter-layer wire
    permutations. All angles are linear in the 80-D input.

    Args:
        n_qubits (int): Number of qubits.
        n_layers (int, optional): Number of encoding layers. Defaults to 4.
        alpha_base (float, optional): Base rotation scale. Defaults to pi.
        layer_scale (float, optional): Per-layer multiplicative growth factor step; 
            effective multiplier is 1 + (layer_scale-1)*l. Defaults to 1.25.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        alpha_base: float = float(np.pi),
        layer_scale: float = 1.25,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.alpha_base: float = float(alpha_base)
        self.layer_scale: float = float(layer_scale)

        # fixed settings
        self._input_dim: int = 80
        self._srht_dim: int = 1 << (int(math.ceil(math.log2(self._input_dim))))  # next power of 2

    # ----------------------------- SRHT utilities -----------------------------
    def _fwht_normed(self, v: np.ndarray) -> np.ndarray:
        """Walsh-Hadamard transform normalized by 1/sqrt(m). m must be power of 2."""
        a = np.array(v, dtype=float, copy=True)
        n = a.shape[0]
        h = 1
        while h < n:
            for i in range(0, n, h * 2):
                j_end = i + h
                for j in range(i, j_end):
                    x = a[j]
                    y = a[j + h]
                    a[j] = x + y
                    a[j + h] = x - y
            h *= 2
        a /= math.sqrt(n)
        return a

    def _perm_indices(self, m: int, l: int) -> np.ndarray:
        """Layer-dependent permutation P_l on m elements (deterministic)."""
        # affine permutation i -> (p*i + shift) mod m with odd p (coprime to m)
        p = 2 * (l + 1) + 3  # odd
        shift = (17 * (l + 1)) % m
        idx = (p * np.arange(m, dtype=int) + shift) % m
        return idx

    def _signs_vector(self, m: int, l: int) -> np.ndarray:
        """Deterministic pseudo-random ±1 signs for D_l (balanced)."""
        # parity of popcount(i XOR seed) gives a reasonably mixed sign pattern
        seed = (137 * (l + 1)) & 0xFFFFFFFF
        signs = np.empty(m, dtype=float)
        for i in range(m):
            x = i ^ seed
            # compute parity of bits
            parity = 0
            y = x
            while y:
                parity ^= 1
                y &= y - 1
            signs[i] = 1.0 if parity == 0 else -1.0
        return signs

    def _select_rows(self, m: int, n: int, l: int) -> List[int]:
        """Row selector S_l: pick n near-uniformly spaced indices with layer offset."""
        if n <= 0:
            return []
        step = max(1, m // max(1, n))
        offset = (m // (2 * max(1, n))) * ((l % (2 * n)) + 1)
        return [int((offset + q * step) % m) for q in range(n)]

    def _layer_multiplier(self, l: int) -> float:
        step = max(0.0, self.layer_scale - 1.0)
        return 1.0 + step * float(l)

    def _axes_for_layer(self, n: int, l: int) -> List[str]:
        axes_cycle = ("x", "y", "z")
        return [axes_cycle[(q + l) % 3] for q in range(n)]

    # ----------------------------- mixers & expander ----------------------------
    def _clifford_mixer(self) -> None:
        # fixed H/S pattern
        for q in range(self.n_qubits):
            if (q % 2) == 0:
                qml.Hadamard(wires=q)
            else:
                qml.S(wires=q)

    def _cz_expander(self) -> None:
        # constant across layers: CZ ring + step-2 chords on even anchors
        n = self.n_qubits
        if n < 2:
            return
        # ring
        for i in range(n):
            j = (i + 1) % n
            if i < j:
                qml.CZ(wires=[i, j])
        # chords (i, i+2) on even i to keep sparsity
        if n >= 4:
            for i in range(0, n, 2):
                j = (i + 2) % n
                if i < j:
                    qml.CZ(wires=[i, j])

    def _wire_perm(self, l: int) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return list(range(n))
        shift = (l + 1) % n
        perm = [(i + shift) % n for i in range(n)]
        if (l % 2) == 1:
            perm = list(reversed(perm))
        return perm

    # -------------------------------- feature map -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self._input_dim, "Input must have shape (80,)"
        n = self.n_qubits
        if n == 0:
            return

        # initial H^{\otimes n}
        for q in range(n):
            qml.Hadamard(wires=q)

        m = self._srht_dim  # power of two >= 80
        # zero-pad input to length m
        x_pad = np.zeros(m, dtype=float)
        x_pad[: self._input_dim] = x

        for l in range(self.n_layers):
            # SRHT: A^{(l)} = S_l D_l H P_l
            perm = self._perm_indices(m=m, l=l)
            signs = self._signs_vector(m=m, l=l)
            sel = self._select_rows(m=m, n=n, l=l)

            z = x_pad[perm]
            y = self._fwht_normed(z)  # normalized by 1/sqrt(m)
            u = signs * y
            # L1 row-normalization for Hadamard rows adds another 1/sqrt(m)
            theta_vals = (u[sel] / math.sqrt(m)) * (self.alpha_base * self._layer_multiplier(l))

            # axis-shuffled single-qubit rotations
            axes = self._axes_for_layer(n=n, l=l)
            for q, axis in enumerate(axes):
                phi = float(theta_vals[q])
                if axis == "x":
                    qml.RX(phi=phi, wires=q)
                elif axis == "y":
                    qml.RY(phi=phi, wires=q)
                else:
                    qml.RZ(phi=phi, wires=q)

            # fixed mixers and expander
            self._clifford_mixer()
            self._cz_expander()

            # inter-layer wire permutation
            if n >= 2:
                wperm = self._wire_perm(l=l)
                qml.Permute(permutation=wperm, wires=list(range(n)))
