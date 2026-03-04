import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Anchor Chain RY Feature Map

    In the Dual-Anchor Chain RY Feature Map, the 80 PCA-reduced features are divided into 8 sequential groups of 10.
    Each feature is encoded using an RY rotation with an angle of π·x, preserving all details of the original input.
    Within each group, cyclic entanglement is established by applying CZ gates in a closed ring configuration.
    To promote global connectivity, a dual-anchor inter-group entanglement layer is applied between adjacent groups (groups 0 to 6):
      - One CZ gate couples the last qubit of the current group to the first qubit of the next group.
      - A second CZ gate couples the 6th qubit (index 5) of the current group to the 6th qubit of the next group.
    For sequential encoding (when n_qubits equals features_per_block, e.g. 10 qubits), only the first anchor linking is applied
    due to qubit reuse.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10) -> None:
        """
        Initialize the Dual-Anchor Chain RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of groups (blocks) to partition the input features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Anchor Chain RY Feature Map.

        The circuit performs the following steps:
          1. Partition the 80-dimensional input vector into 8 groups of 10 features each.
          2. For each group, encode each feature onto a qubit via an RY rotation with angle = π * x_i.
          3. Establish cyclic entanglement within each group by applying CZ gates in a ring configuration.
          4. For adjacent groups (groups 0 to 6):
             - Apply a CZ gate linking the last qubit of the current group to the first qubit of the next group.
             - Apply a CZ gate linking the 6th qubit (index 5) of the current group to the 6th qubit of the next group.
          5. In sequential encoding (n_qubits == features_per_block), due to qubit reuse,
             only the first anchor linking is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (blocks * features_per_block,), i.e., (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be of dimension {expected_dim}.")

        # Case 1: Disjoint encoding: distinct qubits for each group if available qubits are sufficient
        if self.n_qubits >= self.blocks * self.features_per_block:
            # Loop over each group
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                # Define the qubit wires for the current group
                group_wires = list(range(start_index, start_index + self.features_per_block))

                # Encode features onto qubits using RY rotations (angle = π * x[i])
                for i, wire in enumerate(group_wires):
                    feature_index: int = start_index + i
                    angle: float = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[wire])

                # Create cyclic entanglement within the group using CZ gates in a ring
                for i in range(self.features_per_block):
                    qml.CZ(wires=[group_wires[i], group_wires[(i + 1) % self.features_per_block]])

            # Apply dual-anchor inter-group entanglement between adjacent groups (groups 0 to 6)
            for g in range(self.blocks - 1):
                # First anchor: link the last qubit of group g to the first qubit of group g+1
                wire_last_current: int = g * self.features_per_block + (self.features_per_block - 1)  # index 9
                wire_first_next: int = (g + 1) * self.features_per_block  # index 0 of next group
                qml.CZ(wires=[wire_last_current, wire_first_next])

                # Second anchor: link the 6th qubit (index 5) of group g to the 6th qubit of group g+1
                wire_anchor_current: int = g * self.features_per_block + 5
                wire_anchor_next: int = (g + 1) * self.features_per_block + 5
                qml.CZ(wires=[wire_anchor_current, wire_anchor_next])

        # Case 2: Sequential encoding: reuse the same set of qubits when n_qubits equals features_per_block
        elif self.n_qubits == self.features_per_block:
            # Process the first group
            for i in range(self.n_qubits):
                angle: float = np.pi * x[i]
                qml.RY(phi=angle, wires=[i])
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])

            # Process subsequent groups
            for g in range(1, self.blocks):
                # Only apply the first anchor linking in sequential encoding due to qubit reuse
                qml.CZ(wires=[self.n_qubits - 1, 0])

                # Encode the next group on the same qubits
                group_start: int = g * self.features_per_block
                for i in range(self.n_qubits):
                    feature_index: int = group_start + i
                    angle: float = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])

                # Apply cyclic entanglement for this group
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
        else:
            raise ValueError(f"For sequential encoding, n_qubits should equal features_per_block ({self.features_per_block}), "
                             f"or disjoint encoding, n_qubits should be at least blocks*features_per_block ({self.blocks * self.features_per_block}).")

        return
