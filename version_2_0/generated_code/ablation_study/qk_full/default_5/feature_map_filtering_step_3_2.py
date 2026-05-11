import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class PLEFMFeatureMap(BaseFeatureMap):
    """Parity-Lift Echo Feature Map (PLE-FM).

    Encodes linear functions of the input into amplitudes and phases, then lifts
    linear Z-rotations to multi-qubit Z-strings via CNOT echo on overlapping
    blocks, followed by shallow Clifford mixing and sparse CZ expanders.

    Args:
        n_qubits (int): Number of qubits.
        n_layers (int, optional): Number of encoding layers. Defaults to 4.
        alpha_y (float, optional): Scale for RY amplitude upload. Defaults to pi.
        beta_parity (float, optional): Scale for block parity-lift RZ. Defaults to 0.7*pi.
        gamma_phase (float, optional): Scale for per-qubit linear RZ within blocks. Defaults to 0.35*pi.
        layer_scale (float, optional): Per-layer multiplicative scaling step (>1 gives growth).
            Effective multiplier is 1 + (layer_scale-1)*l. Defaults to 1.2.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        alpha_y: float = float(np.pi),
        beta_parity: float = float(0.7 * np.pi),
        gamma_phase: float = float(0.35 * np.pi),
        layer_scale: float = 1.2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.alpha_y: float = float(alpha_y)
        self.beta_parity: float = float(beta_parity)
        self.gamma_phase: float = float(gamma_phase)
        self.layer_scale: float = float(layer_scale)

        # fixed settings (not exposed as init args)
        self._input_dim: int = 80  # PCA features
        # block sizes cycle 3,4,5 to induce overlap/diversity irrespective of n
        self._block_cycle: Tuple[int, int, int] = (3, 4, 5)

    # -------------------------- helper: indexing & scaling --------------------------
    def _circ(self, i: int, m: int) -> int:
        return int(i % m)

    def _layer_multiplier(self, l: int) -> float:
        step = max(0.0, self.layer_scale - 1.0)
        return 1.0 + step * float(l)

    def _base_feature_index(self, q: int, l: int) -> int:
        # map (wire, layer) -> base PCA index ensuring coverage
        d = self._input_dim
        n = max(1, self.n_qubits)
        stride = max(1, d // n)
        offset = (7 * l) % d
        return self._circ(q * stride + offset, d)

    # -------------------------- helper: linear forms in x --------------------------
    def _triad_form(self, x: np.ndarray, center: int) -> float:
        # L1-normalized triad: weights sum(|w|)=1.0
        d = self._input_dim
        i0 = self._circ(center, d)
        ip = self._circ(center + 1, d)
        im = self._circ(center - 1, d)
        w0, w1, w_1 = 0.5, 0.3, 0.2
        return float(w0 * x[i0] + w1 * x[ip] + w_1 * x[im])

    def _block_form(self, x: np.ndarray, block: List[int], l: int) -> float:
        # Block-specific contrast form (L1-normalized):
        # coefficients [ +0.35, -0.25, +0.25, -0.15 ]
        d = self._input_dim
        # base index varies with block content and layer
        base = self._circ(sum(block) + 11 * l, d)
        idxs = [self._circ(base + k, d) for k in (0, 1, 5, 13)]
        coeffs = (0.35, -0.25, 0.25, -0.15)
        val = 0.0
        for c, i in zip(coeffs, idxs):
            val += c * float(x[i])
        return float(val)

    def _qubit_phase_form(self, x: np.ndarray, q: int, l: int) -> float:
        # Per-qubit L1-normalized difference: 0.5*(x[i]-x[j])
        d = self._input_dim
        base = self._circ(3 * q + 11 * l, d)
        i = base
        j = self._circ(base + 2, d)
        return 0.5 * float(x[i] - x[j])

    # -------------------------- helper: block schedule & mixing --------------------------
    def _blocks_for_layer(self, l: int) -> List[List[int]]:
        # Construct overlapping blocks around a ring. Sizes cycle 3,4,5.
        n = self.n_qubits
        if n <= 0:
            return []
        size = self._block_cycle[l % len(self._block_cycle)]
        size = min(size, max(1, n))
        # stride ensures overlap; rotate start per layer
        stride = max(1, math.ceil(size / 2))
        start = (l * stride) % n
        blocks: List[List[int]] = []
        # generate until we loop over all wires
        covered = 0
        idx = start
        while covered < n:
            block = [self._circ(idx + k, n) for k in range(size)]
            blocks.append(block)
            idx = self._circ(idx + stride, n)
            covered += stride
        return blocks

    def _clifford_mix(self, l: int) -> None:
        # Shallow H/S pattern for axis mixing
        for q in range(self.n_qubits):
            if ((q + l) % 2) == 0:
                qml.H(wires=q)
            else:
                qml.S(wires=q)

    def _expander_cz(self, l: int) -> None:
        # Sparse CZ layer with layer-dependent hop distance
        n = self.n_qubits
        if n < 2:
            return
        hop = 2 if (l % 2 == 0) else 3
        hop = hop % n
        if hop == 0:
            hop = 1
        for i in range(n):
            j = (i + hop) % n
            if i < j:
                qml.CZ(wires=[i, j])

    def _perm_for_layer(self, l: int) -> List[int]:
        # Rotate by l+1 and alternate reversal
        n = self.n_qubits
        if n <= 1:
            return list(range(n))
        shift = (l + 1) % n
        perm = [self._circ(i + shift, n) for i in range(n)]
        if (l % 2) == 1:
            perm = list(reversed(perm))
        return perm

    # -------------------------------- main circuit --------------------------------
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

        for l in range(self.n_layers):
            layer_mult = self._layer_multiplier(l)

            # 1) Raw amplitude upload via RY with L1-normalized triads
            for q in range(n):
                center = self._base_feature_index(q=q, l=l)
                val_y = self._triad_form(x=x, center=center)
                phi_y = float(self.alpha_y * layer_mult * val_y)
                qml.RY(phi=phi_y, wires=q)

            # 2) Parity-lift echo on overlapping blocks
            blocks = self._blocks_for_layer(l=l)
            for block in blocks:
                if not block:
                    continue
                # choose root (last element) for better fan-in locality after permutes
                root = block[-1]
                others = [q for q in block if q != root]
                # compute parity onto root via CNOT fan-in
                for q in others:
                    qml.CNOT(wires=[q, root])
                # block linear phase on root
                theta_B = float(self.beta_parity * layer_mult * self._block_form(x=x, block=block, l=l))
                qml.RZ(phi=theta_B, wires=root)
                # uncompute parity
                for q in reversed(others):
                    qml.CNOT(wires=[q, root])
                # optional per-qubit linear phases for diversity
                for q in block:
                    theta_q = float(self.gamma_phase * layer_mult * self._qubit_phase_form(x=x, q=q, l=l))
                    qml.RZ(phi=theta_q, wires=q)

            # 3) Fixed mixers: shallow Clifford + sparse CZ expander
            self._clifford_mix(l=l)
            self._expander_cz(l=l)

            # 4) Inter-layer permutation
            perm = self._perm_for_layer(l=l)
            if n >= 2:
                qml.Permute(permutation=perm, wires=list(range(n)))
