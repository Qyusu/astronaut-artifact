import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedCrossBlockMixerFeatureMap(BaseFeatureMap):
    """Interleaved Cross-Block Mixer Feature Map.

    This feature map partitions an 80-dimensional input vector into several blocks (8 blocks for a 10-qubit device).
    For each block, the following operations are applied in order:
      1. An interleaved permutation is applied to rearrange the qubit order. For even-indexed blocks, a cyclic shift by two positions
         is applied; for odd-indexed blocks, a full reversal permutation is used.
      2. Each qubit is encoded via an RY rotation with angle π * x, where x is the corresponding PCA feature.
      3. A cyclic (nearest-neighbor) entanglement layer is applied using CZ gates between adjacent qubits with periodic boundary conditions.
      4. A dedicated cross-block CZ gate is applied that connects the last qubit of the current block to the first qubit of the next block
         (this is omitted for the final block).
      5. A next-nearest neighbor entanglement layer is applied using CZ gates between qubits separated by one intermediary qubit.

    All operations are fixed and non-trainable, ensuring linear feature encoding suitable for high-accuracy QSVM classification.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Interleaved Cross-Block Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input vector, n_qubits is expected to be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def _apply_cyclic_shift_by_two(self) -> None:
        """Apply a cyclic shift permutation by two positions on the qubits using SWAP gates.

        This permutation rearranges the qubits from [0, 1, 2, ..., n_qubits-1] to [2, 3, ..., n_qubits-1, 0, 1] by performing two successive
        cyclic shift-by-one operations.
        """
        # Perform two consecutive cyclic shifts by one
        for _ in range(2):
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

    def _apply_reversal_permutation(self) -> None:
        """Apply a full reversal permutation on the qubits using SWAP gates.

        This permutation reverses the order of the qubits, mapping [0, 1, 2, ..., n_qubits-1] to [n_qubits-1, ..., 2, 1, 0].
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved Cross-Block Mixer Feature Map.

        The input vector x (of shape (80,)) is partitioned into blocks of size n_qubits. For each block:
          1. An interleaved permutation is applied:
               - Even-indexed blocks: cyclic shift by two positions.
               - Odd-indexed blocks: full reversal permutation.
          2. Features are encoded using RY rotations with angles equal to π multiplied by the corresponding feature value.
          3. A cyclic entanglement layer is applied with CZ gates between each qubit and its nearest neighbor (using periodic boundary conditions).
          4. A cross-block CZ gate connects the last qubit of the current block with the first qubit of the next block (skipped for the final block).
          5. A next-nearest neighbor entanglement layer is applied with CZ gates between each qubit and the qubit two positions ahead (modulo n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each feature is normalized to the range [0, 1].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # e.g., 8 blocks for 80 features with 10 qubits per block

        for block in range(num_blocks):
            # Apply interleaved permutation based on block index
            if block % 2 == 0:
                # Even-indexed block: cyclic shift by two positions
                self._apply_cyclic_shift_by_two()
            else:
                # Odd-indexed block: full reversal permutation
                self._apply_reversal_permutation()

            # Determine the starting index for the current block
            start_index: int = block * self.n_qubits

            # 1. Feature encoding: apply RY rotations with angle = π * feature_value
            for i in range(self.n_qubits):
                feature_index: int = start_index + i
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])

            # 2. First entanglement layer: cyclic (nearest-neighbor) CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # 3. Cross-block entanglement: connect last qubit of current block with first qubit of next block
            if block < num_blocks - 1:
                qml.CZ(wires=[self.n_qubits - 1, 0])

            # 4. Second entanglement layer: next-nearest neighbor CZ gates
            for i in range(self.n_qubits):
                next2_i: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_i])
