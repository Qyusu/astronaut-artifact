import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PostEntanglementPermutationEnhancedFeatureMap(BaseFeatureMap):
    """Post-Entanglement Permutation Enhanced Feature Map.

    This feature map partitions an 80-dimensional input into blocks, each corresponding to a layer on a 10-qubit system.
    For each block, the following operations are applied sequentially on the 10 qubits:
      1. Feature encoding: Each of the 10 PCA-reduced features is embedded via an RY rotation with angle π·x.
      2. Nearest-neighbor entanglement: A cyclic layer of CZ gates is applied between adjacent qubits (with periodic boundary conditions).
      3. Next-nearest neighbor entanglement: A second entanglement layer applies CZ gates between qubits separated by one intermediary qubit.
      4. Extended cross-block entanglement: If not the final block, the block is connected to the next block via two CZ gates: one linking the last qubit to the first qubit and the other linking the penultimate qubit to the second qubit.
      5. Post-entanglement fixed permutation: A fixed permutation is applied using SWAP gates to further mix features. In this implementation, a simple pairwise swap is used as a placeholder 
         (swapping qubits 0<->1, 2<->3, 4<->5, 6<->7, and 8<->9), which can be replaced with any optimized permutation based on PCA correlations.

    The design is independent of the number of qubits, though here it is executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Post-Entanglement Permutation Enhanced Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this is expected to be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def _apply_post_permutation(self) -> None:
        """Apply a fixed post-entanglement permutation using SWAP gates.

        In this placeholder implementation, we perform pairwise swaps:
            Swap qubit 0 with 1, 2 with 3, 4 with 5, 6 with 7, and 8 with 9.
        This fixed permutation can be determined offline from PCA correlation metrics and optimized as needed.
        """
        # Swap qubits 0 and 1
        qml.SWAP(wires=[0, 1])
        # Swap qubits 2 and 3
        qml.SWAP(wires=[2, 3])
        # Swap qubits 4 and 5
        qml.SWAP(wires=[4, 5])
        # Swap qubits 6 and 7
        qml.SWAP(wires=[6, 7])
        # Swap qubits 8 and 9
        qml.SWAP(wires=[8, 9])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Post-Entanglement Permutation Enhanced Feature Map.

        The input vector x (of shape (80,)) is partitioned into blocks of size n_qubits. For each block, the following operations are applied:
          1. Encode features via RY rotations with angle = π * feature_value.
          2. Apply a cyclic (nearest-neighbor) CZ entanglement layer.
          3. Apply a next-nearest neighbor CZ entanglement layer.
          4. For all but the final block, apply extended cross-block entanglement by connecting the last qubit with the first qubit and the penultimate qubit with the second qubit.
          5. Apply a post-entanglement fixed permutation using SWAP gates to rearrange the qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each element is assumed to be normalized in [0, 1].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # e.g., 8 blocks for 80 features with 10 qubits per block

        for block in range(num_blocks):
            # Determine starting index for the current block
            start_index: int = block * self.n_qubits

            # 1. Feature encoding: Apply RY rotations with angle = π * x_feature
            for i in range(self.n_qubits):
                feature_index: int = start_index + i
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])

            # 2. First entanglement layer: Cyclic nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # 3. Second entanglement layer: Next-nearest neighbor CZ gates
            for i in range(self.n_qubits):
                next2_i: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_i])

            # 4. Extended cross-block entanglement:
            #   Connect the last qubit with the first qubit and the penultimate qubit with the second qubit
            if block < num_blocks - 1:
                qml.CZ(wires=[self.n_qubits - 1, 0])  # Last qubit (index n_qubits-1) with first qubit (index 0)
                qml.CZ(wires=[self.n_qubits - 2, 1])  # Penultimate qubit (index n_qubits-2) with second qubit (index 1)

            # 5. Apply post-entanglement fixed permutation
            self._apply_post_permutation()
