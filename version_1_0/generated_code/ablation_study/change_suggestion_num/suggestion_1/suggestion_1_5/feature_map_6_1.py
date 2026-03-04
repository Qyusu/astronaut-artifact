import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Link Chain RY Feature Map

    This feature map encodes an 80-dimensional input (obtained via PCA) into a quantum circuit as follows:
      - The 80 features are partitioned into 8 groups (blocks) of 10 features each.
      - In each group, each feature is encoded on a qubit using an RY rotation with angle (π * feature_value).
      - A cyclic entanglement is applied within each group by executing CZ gates in a ring configuration.
      - To capture global correlations, a dual-link inter-group entanglement layer is applied between adjacent groups.
          * The first link couples the last qubit of group g with the first qubit of group g+1.
          * The second link couples the central (5th) qubit of group g with the central (5th) qubit of group g+1.
      - Optionally, a Bit Flip Tolerance (BFT) mitigation can be applied by executing an RX rotation on the target qubit after each inter-group link.

    The circuit supports two encoding strategies:
      1. Disjoint Encoding: If enough qubits are available (n_qubits >= blocks*features_per_block), each group is mapped to a unique set of qubits.
      2. Sequential Encoding: If n_qubits equals features_per_block (e.g. 10 qubits), the same qubits are reused sequentially for all 8 groups.

    Note: In the sequential encoding, due to qubit reuse, only the first (last-to-first) inter-group link is applied, and the central link is omitted.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, bft: float = 0.0) -> None:
        """
        Initialize the Dual-Link Chain RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of groups to partition the 80 features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
            bft (float, optional): Bit Flip Tolerance parameter (angle for RX rotation) for error mitigation. Defaults to 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.bft: float = bft

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Link Chain RY Feature Map.
        
        The circuit performs the following operations:
          1. Partitions the 80-dimensional input vector into 8 groups of 10 features each.
          2. For each group:
             - Each feature is encoded onto a qubit using an RY rotation with angle = π * feature_value.
             - A cyclic entanglement is established by applying CZ gates in a ring configuration among the 10 qubits.
          3. For adjacent groups (from group 0 to group 6), dual inter-group links are applied:
             - A CZ gate links the last qubit of group g with the first qubit of group g+1.
             - A CZ gate links the central (5th) qubit of group g with the central (5th) qubit of group g+1.
          4. Optionally, if the BFT parameter is non-zero, an RX rotation (with angle equal to bft) is applied
             on the target qubit immediately after each linking CZ gate to mitigate bit flip errors.
        
        The circuit supports either disjoint encoding (using separate qubits for each group) or sequential encoding
        (reusing the same 10 qubits for all groups).
        
        Args:
            x (np.ndarray): Input feature vector of shape (blocks*features_per_block,), i.e., (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be of dimension {expected_dim}.")

        # Disjoint encoding: separate qubits for each group
        if self.n_qubits >= self.blocks * self.features_per_block:
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                # Define the qubit wires for the current group
                group_wires = list(range(start_index, start_index + self.features_per_block))
                # Encode each feature with an RY rotation
                for i, wire in enumerate(group_wires):
                    feature_index: int = start_index + i
                    angle: float = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[wire])
                # Apply cyclic entanglement within the group (ring configuration)
                for i in range(len(group_wires)):
                    current_wire: int = group_wires[i]
                    next_wire: int = group_wires[(i + 1) % len(group_wires)]
                    qml.CZ(wires=[current_wire, next_wire])

            # Apply dual-link inter-group entanglement between adjacent groups
            for g in range(self.blocks - 1):
                # First link: last qubit of group g and first qubit of group g+1
                wire_last_current: int = (g + 1) * self.features_per_block - 1
                wire_first_next: int = (g + 1) * self.features_per_block
                qml.CZ(wires=[wire_last_current, wire_first_next])
                if self.bft != 0.0:
                    qml.RX(phi=self.bft, wires=[wire_first_next])
                
                # Second link: central (5th) qubit of group g and group g+1
                # Here, we use index 4 (0-indexed) to represent the 5th qubit in a group
                wire_central_current: int = g * self.features_per_block + 4
                wire_central_next: int = (g + 1) * self.features_per_block + 4
                qml.CZ(wires=[wire_central_current, wire_central_next])
                if self.bft != 0.0:
                    qml.RX(phi=self.bft, wires=[wire_central_next])
        
        # Sequential encoding: reuse the same set of qubits for each group
        elif self.n_qubits == self.features_per_block:
            # Encode the first group
            for i in range(self.n_qubits):
                angle: float = np.pi * x[i]
                qml.RY(phi=angle, wires=[i])
            # Apply cyclic entanglement for the first group
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])
            
            # For subsequent groups, apply inter-group linking and encoding sequentially
            for g in range(1, self.blocks):
                # First dual link: link previous group's last qubit with current group's first qubit
                qml.CZ(wires=[self.n_qubits - 1, 0])
                if self.bft != 0.0:
                    qml.RX(phi=self.bft, wires=[0])
                
                # In sequential encoding, the central qubit is the same across groups, so we skip the second (central) link
                
                # Encode the current group on the same qubits
                group_start: int = g * self.features_per_block
                for i in range(self.n_qubits):
                    feature_index: int = group_start + i
                    angle: float = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                # Apply cyclic entanglement for the current group
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
        else:
            raise ValueError(f"For sequential encoding, n_qubits should equal features_per_block ({self.features_per_block}), "
                             f"or disjoint encoding, n_qubits should be at least blocks*features_per_block ({self.blocks * self.features_per_block}).")
        
        return
