import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BoundaryLinkedAlternatingPermutationFeatureMap(BaseFeatureMap):
    """Boundary-Linked Alternating Permutation Feature Map.

    This feature map divides an 80-dimensional PCA-reduced feature vector into 8 sequential blocks of 10 features.
    For each block:
      1. A fixed permutation is applied: even-indexed blocks use a cyclic permutation (left shift by one), while odd-indexed
         blocks use a reversal permutation.
      2. Each qubit is encoded with an RY rotation with an angle of π multiplied by the corresponding feature value.
      3. Two entanglement layers are applied: a cyclic (nearest-neighbor) CZ layer and a next-nearest neighbor CZ layer
         (both using periodic boundary conditions).
      4. A cross-block CZ gate connects the last qubit of the current block to the first qubit of the subsequent block,
         thereby linking features across blocks (this gate is not applied for the final block).

    Note: Although the design is general, the circuit will be executed on a 10-qubit simulator, and the input feature
          vector is expected to have a length of 80 (8 blocks × 10 features).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Boundary-Linked Alternating Permutation Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this feature map, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic (left-shift) permutation on the qubits using SWAP gates.

        This permutation rotates the qubits such that the state on qubit 0 moves to qubit n_qubits-1, and all others shift left by one.
        The implementation performs a series of SWAP gates between adjacent qubits.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_reversal_permutation(self) -> None:
        """Apply a full reversal permutation on the qubits using SWAP gates.

        This permutation reverses the order of qubits. For n_qubits=10, it swaps qubit 0 with qubit 9, qubit 1 with qubit 8, etc.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Boundary-Linked Alternating Permutation Feature Map.

        The input data (an 80-dimensional vector) is partitioned into 8 blocks of 10 features each. For each block:
          - Apply a fixed permutation: cyclic permutation for even-indexed blocks and reversal for odd-indexed blocks.
          - Encode each feature via an RY rotation with angle π·x.
          - Apply a cyclic entanglement layer using CZ gates between adjacent qubits (with periodic boundary conditions).
          - Apply a next-nearest neighbor entanglement layer using CZ gates between qubits separated by one intermediate qubit.
          - If it is not the last block, apply a cross-block CZ gate connecting the last qubit of the current block to 
            the first qubit of the next block.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each feature is normalized to [0, 1].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # Expected to be 8 for an 80-dimensional vector with 10 qubits

        for block in range(num_blocks):
            # Apply alternating permutation: cyclic for even-indexed blocks, reversal for odd-indexed blocks.
            if block % 2 == 0:
                self._apply_cyclic_permutation()
            else:
                self._apply_reversal_permutation()

            # Determine the starting index for the current block
            start_index: int = block * self.n_qubits

            # 1. Encode features using RY rotations with angle = π * feature_value
            for i in range(self.n_qubits):
                feature_index: int = start_index + i
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])

            # 2. First entanglement layer: apply CZ gates between adjacent qubits in a cyclic manner
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # 3. Second entanglement layer: apply CZ gates between next-nearest neighbors (with periodic boundary conditions)
            for i in range(self.n_qubits):
                next2_i: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_i])

            # 4. Cross-block entanglement: link the last qubit of the current block with the first qubit of the next block
            #    Do not apply this for the final block
            if block < num_blocks - 1:
                qml.CZ(wires=[self.n_qubits - 1, 0])
