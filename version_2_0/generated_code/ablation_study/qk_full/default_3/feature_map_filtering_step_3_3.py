import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class CFPSHDFeatureMap(BaseFeatureMap):
    """CF-PSHD: Collision-Free Partitioned Sketch with Hadamard Diffusion.

    Per block, partitions the 80 features into Q disjoint bins (no collisions), aggregates each
    bin with orthogonal ±1 sign codes into two signed sums, and encodes them as RY/RZ angles.
    Each block then applies H^⊗Q, brickwork CZ with alternating offsets, and H^⊗Q to diffuse
    and couple information. Partitions rotate across blocks, and sign codes refresh deterministically.

    Args:
        n_qubits (int): number of qubits
        coverage (float, optional): coverage multiplier C controlling the number of blocks via
            B = ceil(C * 80 / (2Q)). Higher C increases reuploading depth. Default: 2.0
        alpha (float, optional): global coefficient for RY angles. Default: pi
        beta (float, optional): global coefficient for RZ angles. Default: pi
        seed (int, optional): seed for deterministic partition/sign schedules. Default: 1337

    Notes:
        - Input x is expected to be shape (80,) with values in [0, 1].
        - All data angles are strictly linear in x; there are no trainable parameters.
        - The construction is qubit-count agnostic and scales via the coverage parameter.
    """

    def __init__(
        self,
        n_qubits: int,
        coverage: float = 2.0,
        alpha: float = float(np.pi),
        beta: float = float(np.pi),
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage: float = float(coverage)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.seed: int = int(seed)

        # fixed dataset dimensionality (post-PCA)
        self._n_features: int = 80

        # internal constants (non-essential tuning knobs)
        self._partition_stride: int = 13  # coprime with 80, drives circulant partition rotation

        # compute number of blocks
        Q = max(1, self.n_qubits)
        self._n_blocks: int = int(math.ceil(self.coverage * self._n_features / (2 * Q)))
        if self._n_blocks < 1:
            self._n_blocks = 1

        # precompute partitions and associated sign codes
        self._bins: List[List[np.ndarray]] = self._build_partitions()
        self._s_signs, self._t_signs = self._build_signs()

    # ------------------------ schedule utilities ------------------------
    def _build_partitions(self) -> List[List[np.ndarray]]:
        """Create disjoint partitions for each block using a circulant rotation.

        Returns:
            bins: List over blocks; each entry is a list of length Q with np.ndarray indices
                for the features assigned to that qubit in the block. Within a block, the union
                of bins equals {0..79} and bins are disjoint.
        """
        F = self._n_features
        Q = self.n_qubits
        B = self._n_blocks

        # compute bin sizes as equal as possible (difference <= 1)
        base = F // max(1, Q)
        rem = F % max(1, Q)
        sizes = [base + 1 if q < rem else base for q in range(Q)] if Q > 0 else []

        # handle Q > F: some bins will be size 0
        if Q > F:
            sizes = [1] * F + [0] * (Q - F)

        bins: List[List[np.ndarray]] = []
        for b in range(B):
            offset = (b * self._partition_stride) % F
            order = [(offset + i) % F for i in range(F)]
            start = 0
            block_bins: List[np.ndarray] = []
            for q in range(Q):
                m = sizes[q] if q < len(sizes) else 0
                if m > 0:
                    idxs = np.array(order[start : start + m], dtype=int)
                else:
                    idxs = np.empty((0,), dtype=int)
                start += m
                block_bins.append(idxs)
            bins.append(block_bins)
        return bins

    def _hadamard(self, n: int) -> np.ndarray:
        """Construct Walsh-Hadamard matrix of size n (n must be power of two). Values in {+1, -1}."""
        if n == 1:
            return np.array([[1]], dtype=int)
        H = np.array([[1]], dtype=int)
        m = 1
        while m < n:
            top = np.concatenate([H, H], axis=1)
            bottom = np.concatenate([H, -H], axis=1)
            H = np.concatenate([top, bottom], axis=0)
            m *= 2
        return H

    def _build_signs(self) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]]]:
        """Build ±1 sign vectors for each (block, qubit) bin using Walsh-Hadamard rows.

        For a bin of length m, choose L=2^ceil(log2 m). Select two distinct rows r1, r2 that vary
        with (b, q) to refresh across blocks, then restrict to the first m entries.
        """
        B = self._n_blocks
        Q = self.n_qubits
        s_signs: List[List[np.ndarray]] = []
        t_signs: List[List[np.ndarray]] = []

        for b in range(B):
            s_row_list: List[np.ndarray] = []
            t_row_list: List[np.ndarray] = []
            for q in range(Q):
                m = int(self._bins[b][q].size)
                if m == 0:
                    s_row_list.append(np.empty((0,), dtype=float))
                    t_row_list.append(np.empty((0,), dtype=float))
                    continue
                if m == 1:
                    s_row_list.append(np.array([1.0], dtype=float))
                    t_row_list.append(np.array([-1.0], dtype=float))
                    continue

                L = 1 << (int(math.ceil(math.log2(m))))
                H = self._hadamard(L)
                # choose distinct rows (avoid always using row 0)
                r1 = (b + q + 1) % L
                if r1 == 0:
                    r1 = 1
                r2 = (3 * b + 5 * q + 2) % L
                if r2 == r1:
                    r2 = (r2 + 1) % L
                    if r2 == 0:
                        r2 = 1
                s_vec = H[r1, :m].astype(float)
                t_vec = H[r2, :m].astype(float)
                s_row_list.append(s_vec)
                t_row_list.append(t_vec)
            s_signs.append(s_row_list)
            t_signs.append(t_row_list)
        return s_signs, t_signs

    def _apply_entangler(self, block_index: int) -> None:
        """Apply brickwork CZ with alternating offsets; close ring on odd offset."""
        Q = self.n_qubits
        if Q <= 1:
            return
        parity = block_index % 2
        start = parity
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        if parity == 1:
            qml.CZ(wires=[Q - 1, 0])

    # ----------------------------- circuit -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CF-PSHD feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        B = self._n_blocks

        for b in range(B):
            # local per-qubit encodings via signed aggregation
            for q in range(Q):
                bin_idx = self._bins[b][q]
                if bin_idx.size == 0:
                    continue
                s_vec = self._s_signs[b][q]
                t_vec = self._t_signs[b][q]
                # compute signed sums s_{b,q} and t_{b,q}
                x_bin = x[bin_idx]
                s_sum = float(np.dot(s_vec, x_bin))
                t_sum = float(np.dot(t_vec, x_bin))
                # RZ then RY (both strictly linear in x)
                qml.RZ(phi=self.beta * t_sum, wires=q)
                qml.RY(phi=self.alpha * s_sum, wires=q)

            # Hadamard diffusion, entanglement, and second diffusion
            for q in range(Q):
                qml.Hadamard(wires=q)
            self._apply_entangler(block_index=b)
            for q in range(Q):
                qml.Hadamard(wires=q)
