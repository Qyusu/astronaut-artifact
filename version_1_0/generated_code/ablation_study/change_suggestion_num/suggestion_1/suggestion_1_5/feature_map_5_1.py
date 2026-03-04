import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Uniform Adjacent Group Coupling RY Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into 8 sequential groups, each
    containing 10 features. For each group, the 10 features are encoded on a dedicated 10-qubit sub-register using
    an RY rotation with an angle of π multiplied by the normalized feature value. This is followed by a cyclic (ring)
    entanglement layer that applies CZ gates between neighboring qubits within the group. Finally, to integrate global
    interactions, a uniform inter-group coupling layer is applied: for each adjacent pair of groups (from group 0 to
    group 6), fixed CZ gates are applied between corresponding qubits of the two groups.

    Note:
      - It is assumed that the total number of qubits (n_qubits) is at least blocks * features_per_block. In a typical
        implementation aligned with this design, one would have n_qubits = 80. 
      - The design is conceptually independent of the number of qubits, but the present implementation follows the
        specified grouping to capture both local (intra-group) and global (inter-group) correlations.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10) -> None:
        """
        Initialize the Uniform Adjacent Group Coupling RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits. For correct operation, n_qubits should be at least blocks * features_per_block.
            blocks (int, optional): Number of groups to partition the 80 features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Adjacent Group Coupling RY Feature Map.

        The circuit follows these steps:
          1. Partition the input vector (of dimension blocks * features_per_block) into sequential groups.
          2. Within each group:
             - Encode each feature using an RY rotation with angle = π * x_feature on its corresponding qubit.
             - Apply a cyclic entanglement layer by connecting each qubit to its neighbor (with periodic boundary conditions) using CZ gates.
          3. Apply a uniform inter-group coupling layer by entangling adjacent groups: for each adjacent group pair,
             a CZ gate is applied between corresponding qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (blocks * features_per_block, ).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be of dimension {expected_dim}.")

        # Ensure that enough qubits are available
        if self.n_qubits < expected_dim:
            raise ValueError(f"n_qubits ({self.n_qubits}) is less than the required qubits ({expected_dim}) for this feature map.")

        # Intra-group encoding and cyclic entanglement
        for g in range(self.blocks):
            group_start: int = g * self.features_per_block

            # Encode features within the group using RY rotations
            for i in range(self.features_per_block):
                qubit: int = group_start + i
                angle: float = np.pi * x[group_start + i]
                qml.RY(angle, wires=qubit)

            # Apply cyclic (ring) entanglement within the group using CZ gates
            for i in range(self.features_per_block):
                current_wire: int = group_start + i
                next_wire: int = group_start + ((i + 1) % self.features_per_block)
                qml.CZ(wires=[current_wire, next_wire])

        # Uniform inter-group coupling between each adjacent group pair
        for g in range(self.blocks - 1):
            group_start_current: int = g * self.features_per_block
            group_start_next: int = (g + 1) * self.features_per_block
            for i in range(self.features_per_block):
                wire_current: int = group_start_current + i
                wire_next: int = group_start_next + i
                qml.CZ(wires=[wire_current, wire_next])

        return