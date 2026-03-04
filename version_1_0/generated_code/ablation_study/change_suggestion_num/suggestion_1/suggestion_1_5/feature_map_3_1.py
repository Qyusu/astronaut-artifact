import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Hierarchical Block RY Feature Map.

    This feature map encodes an 80-dimensional input vector by first partitioning it into 8 sequential
    groups of 10 features. For each group, every qubit is rotated about the Y-axis by an angle equal to π
    multiplied by its corresponding normalized feature. After applying the local RY rotations, a cyclic entanglement
    is introduced by applying controlled-Z (CZ) gates in a ring topology among the 10 qubits. 
    
    Building on the local block encoding, the design further incorporates a hierarchical inter-group
    entanglement mechanism. In a first-level inter-group layer, a CZ layer is applied that mimics the coupling
    of adjacent groups (e.g. groups 0 & 1, 2 & 3, etc.) by using a pairing pattern (here, pairing qubits with an offset
    of 5). In a second-level inter-group layer, another CZ layer with a different pairing (using an offset of 3)
    is applied to simulate the coupling between larger blocks of groups. 
    
    Note:
      - Although the ideal design envisions independent registers for each group, this implementation
        re-uploads data sequentially onto a 10-qubit device, which is the available simulator.
      - The RY rotation angles are fixed (non-trainable) and directly scaled by π times the normalized feature value.

    Args:
        n_qubits (int): Number of qubits available for the circuit. For this feature map, it is expected to be 10.
    """

    def __init__(self, n_qubits: int) -> None:
        """
        Initialize the Hierarchical Block RY Feature Map.

        Args:
            n_qubits (int): Number of qubits. Should be set to 10 for the current simulator.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hierarchical Block RY Feature Map.

        The 80-dimensional input vector x is split into 8 sequential groups of 10 features each.
        For each group:
          - Each of the 10 qubits is rotated about the Y-axis by an angle equal to π * x_feature.
          - A cyclic entanglement layer is applied by connecting each qubit to its neighbor in a ring (using CZ gates).
        After processing all 8 groups, two additional hierarchical entanglement layers are applied:
          - The first-level inter-group entanglement is simulated by a CZ layer pairing qubits with an offset of 5.
          - The second-level inter-group entanglement is simulated by a CZ layer pairing qubits with an offset of 3.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must be 80-dimensional.")

        # There are 8 groups; each group processes 10 features.
        n_groups: int = 8
        features_per_group: int = 10

        # Process each group sequentially
        for g in range(n_groups):
            start_idx: int = g * features_per_group
            # Apply local RY rotations for group g
            for i in range(self.n_qubits):
                # Each qubit gets rotated by an angle = π * (corresponding feature)
                angle: float = np.pi * x[start_idx + i]
                qml.RY(phi=angle, wires=[i])
            
            # Apply cyclic (ring) entanglement within the group using CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

        # Hierarchical inter-group entanglement layers
        # First-level inter-group entanglement (simulate coupling of adjacent group pairs)
        # Here we use an offset of 5 to pair qubits from complementary positions
        for i in range(self.n_qubits):
            partner: int = (i + 5) % self.n_qubits
            qml.CZ(wires=[i, partner])
            
        # Second-level inter-group entanglement (simulate coupling of larger blocks)
        # Here we choose an offset of 3 to provide an additional distinct coupling pattern
        for i in range(self.n_qubits):
            partner: int = (i + 3) % self.n_qubits
            qml.CZ(wires=[i, partner])

        # End of feature map circuit
        return
