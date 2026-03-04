import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiPermutationCrossBlockMixerFeatureMap(BaseFeatureMap):
    """Bi-Permutation Cross-Block Mixer Feature Map.

    This feature map employs a two-step deterministic permutation strategy within a block encoding framework to maximize feature interleaving while
    strictly adhering to non-trainable, linear encoding constraints. For each 10-qubit block, a fixed pre-encoding permutation is applied to
    rearrange the qubits (e.g. a full reversal) before encoding the features. Then, each qubit is encoded with an RY rotation where the angle is
    set to π multiplied by the corresponding normalized PCA-derived feature value. Within the block, a cyclic nearest-neighbor CZ layer and a
    next-nearest neighbor CZ layer are applied to entangle the qubits. In addition, extended cross-block entanglement connects the boundary qubits
    (and selected intra-block qubits) across successive blocks. Finally, a fixed post-entanglement permutation (e.g. pairwise swaps) is applied to
    further shuffle the qubit configuration. Both permutations are computed offline from PCA analyses, ensuring the overall mapping remains fixed
    and linear.
    
    Note: Although the design concept is independent of the number of qubits, this implementation is intended for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Bi-Permutation Cross-Block Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, the expected value is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def _apply_pre_permutation(self) -> None:
        """Apply a fixed pre-encoding permutation to rearrange qubits.

        In this implementation, a full reversal of the qubit order is used as a placeholder for the pre-encoding permutation.
        That is, qubit 0 is swapped with qubit (n_qubits - 1), qubit 1 with qubit (n_qubits - 2), and so on.
        This operation is intended to mimic an alternating cyclic shift and reversal calculated offline via PCA of the raw features.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_post_permutation(self) -> None:
        """Apply a fixed post-entanglement permutation to shuffle qubit positions.

        In this placeholder implementation, pairwise SWAP operations are applied:
          - Swap qubit 0 with qubit 1
          - Swap qubit 2 with qubit 3
          - Swap qubit 4 with qubit 5
          - Swap qubit 6 with qubit 7
          - Swap qubit 8 with qubit 9
        This fixed permutation simulates a secondary PCA-based reordering applied after entanglement.
        """
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Bi-Permutation Cross-Block Mixer Feature Map.

        The input vector x (of shape (80,)) is partitioned into blocks, each of size n_qubits (10 in this case).
        For each block, the following operations are applied sequentially:
          1. Apply a fixed pre-encoding permutation to rearrange the qubits.
          2. Encode each qubit using an RY rotation with angle = π * (feature value).
          3. Apply a cyclic nearest-neighbor CZ entanglement layer.
          4. Apply a cyclic next-nearest neighbor CZ entanglement layer.
          5. If not the final block, perform extended cross-block entanglement connecting boundary qubits.
          6. Apply a fixed post-entanglement permutation to further shuffle qubit positions.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each element should be normalized in the range [0, 1].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # e.g., 8 blocks for 80 features using 10 qubits per block

        for block in range(num_blocks):
            start_index: int = block * self.n_qubits

            # 1. Apply fixed pre-encoding permutation to rearrange qubits
            self._apply_pre_permutation()

            # 2. Feature encoding: Apply RY rotations with angle = π * x_feature for each qubit
            for i in range(self.n_qubits):
                feature_index: int = start_index + i
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])

            # 3. First entanglement layer: Apply cyclic nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # 4. Second entanglement layer: Apply cyclic next-nearest neighbor CZ gates
            for i in range(self.n_qubits):
                next2_i: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_i])

            # 5. Extended cross-block entanglement: Connect boundary qubits with adjacent block qubits
            #    This is applied if the current block is not the final block.
            if block < num_blocks - 1:
                # Connect the last qubit with the first qubit
                qml.CZ(wires=[self.n_qubits - 1, 0])
                # Connect the penultimate qubit with the second qubit
                qml.CZ(wires=[self.n_qubits - 2, 1])

            # 6. Apply fixed post-entanglement permutation
            self._apply_post_permutation()
