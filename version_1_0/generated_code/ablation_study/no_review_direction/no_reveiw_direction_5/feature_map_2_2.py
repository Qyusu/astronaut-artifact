import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedCyclicPermutedFeatureMap(BaseFeatureMap):
    """Interleaved Cyclic Permuted Feature Map.

    This feature map divides an 80-dimensional PCA-reduced feature vector into 8 sequential blocks of 10 features.
    Before encoding each block, a fixed cyclic permutation (a left shift by a specified number of qubit positions,
    default is 3) is applied to the qubits via a series of SWAP gates. After the permutation, each qubit is encoded
    using an RY rotation with an angle equal to π times the corresponding feature value. The circuit then applies
    two entanglement layers: the first applies a cyclic layer of CZ gates between adjacent qubits (with periodic
    boundary conditions), and the second applies a CZ layer between next-nearest neighbors. This structure is
    designed to mix the features across blocks and enhance global kernel separability for QSVM classification.
    """

    def __init__(self, n_qubits: int, shift: int = 3) -> None:
        """Initialize the Interleaved Cyclic Permuted Feature Map.

        Args:
            n_qubits (int): Number of qubits. For the given problem, n_qubits = 10.
            shift (int, optional): Number of positions to cyclically shift the qubits. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.shift: int = shift

    def _apply_cyclic_permutation(self) -> None:
        """Apply a fixed cyclic permutation to the qubits using SWAP gates.

        The permutation cyclically shifts the qubits to the left by 'shift' positions.
        This is implemented by performing the left-shift operation one position at a time.
        For example, for a left shift by 1 on qubits [0, 1, 2, ..., n-1], the new order becomes
        [1, 2, ..., n-1, 0]. Repeating this 'shift' times yields the desired permutation.
        """
        for _ in range(self.shift):
            # Perform a left cyclic shift by swapping adjacent qubits along the chain
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved Cyclic Permuted Feature Map.

        The 80-dimensional input vector is partitioned into blocks of 10 features. For each block:
        1. A cyclic permutation (shift by 'shift' positions) is applied to the qubits.
        2. Each qubit is encoded with an RY rotation with angle π * feature_value.
        3. A first entanglement layer applies CZ gates between adjacent qubits in a cyclic (ring) topology.
        4. A second entanglement layer applies CZ gates between next-nearest neighbor qubits (using modulo arithmetic).

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each value is normalized in the range [0, 1].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits

        # Process each block sequentially
        for block in range(num_blocks):
            # Apply the fixed cyclic permutation before encoding the block
            self._apply_cyclic_permutation()

            start_index: int = block * self.n_qubits

            # 1. Feature encoding: apply RY rotations with angle = π * feature value on each (permuted) qubit
            for i in range(self.n_qubits):
                feature_index: int = start_index + i
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])

            # 2. First entanglement layer: apply CZ gates between adjacent qubits with periodic boundary conditions
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # 3. Second entanglement layer: apply CZ gates between next-nearest neighbors
            for i in range(self.n_qubits):
                next2_i: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_i])
