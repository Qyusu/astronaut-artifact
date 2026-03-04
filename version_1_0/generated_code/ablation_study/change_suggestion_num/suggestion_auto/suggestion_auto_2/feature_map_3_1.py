import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# This implementation follows the design of "Dual-Local Enhanced Global Feature Map with Adaptive Axes".
# The 80-dimensional normalized input is divided into 4 groups of 20 features. For a 10-qubit system,
# each group is further partitioned so that each qubit receives 2 features, leading to 2 rotation gates per
# qubit in each group. The rotation angles are set to π times the feature values, and the rotation axis
# for each gate is selected via a pre-determined permutation table for each group, enhancing the expressivity
# of the encoding. After the encoding stage, the circuit applies a local entanglement layer using a ring of
# CNOT gates, followed by an additional local entanglement layer using a ring of CZ gates, and concludes
# with two successive rounds of global entanglement via complete graph CZ gates across all qubits.


class DualLocalEnhancedGlobalFeatureMap(BaseFeatureMap):
    """Dual-Local Enhanced Global Feature Map with Adaptive Axes.
    
    The feature map divides an 80-dimensional input into four groups of 20 features. In each group, the 10 qubits
    are each encoded with 2 rotation gates whose angles are given by π times the corresponding feature value.
    The rotation axes for the two gates per qubit are chosen from a fixed permutation table. Following encoding,
    the circuit applies two layers of local entanglement (a ring of CNOT gates and a ring of CZ gates) and then
    two successive rounds of global entanglement using a complete graph of CZ gates over all qubits.
    
    This design is tailored for a 10-qubit hardware, although the encoding mechanism itself is independent of the
    number of qubits.
    """

    def __init__(self, n_qubits: int, global_rounds: int = 2) -> None:
        """Initialize the Dual-Local Enhanced Global Feature Map.

        Args:
            n_qubits (int): The number of qubits (expected to be 10 for this feature map).
            global_rounds (int, optional): Number of rounds for global entanglement. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Feature encoding parameters
        self.total_features: int = 80
        self.n_groups: int = 4        # Dividing the input into 4 groups
        self.group_size: int = 20     # Each group has 20 features
        
        # Pre-determined rotation permutation table for each group
        # Each entry is a two-element list representing the rotation gates for the two features per qubit
        self.rotation_permutations = [
            [qml.RX, qml.RZ],  # Group 0: first gate Rx, second gate RZ
            [qml.RZ, qml.RY],  # Group 1: first gate RZ, second gate RY
            [qml.RY, qml.RX],  # Group 2: first gate RY, second gate RX
            [qml.RX, qml.RY]   # Group 3: first gate Rx, second gate Ry
        ]
        
        self.global_rounds: int = global_rounds

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Local Enhanced Global Feature Map.

        The 80-dimensional input is partitioned into 4 groups of 20 features. In each group, every one of the 10
        qubits is encoded with 2 rotation gates. The rotation angle is π times the feature value, and the rotation
        axis is selected based on a fixed permutation specific to the group. After encoding, a local entanglement
        layer using a ring of CNOT gates, followed by a ring of CZ gates, is applied. Finally, two successive rounds
        of global entanglement using a complete graph of CZ gates are executed across all qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, got {x.shape[0]}")
        
        # Encoding Stage: Process each of the 4 groups
        for group in range(self.n_groups):
            group_offset = group * self.group_size
            # For each qubit, assign 2 features from the group
            for qubit in range(self.n_qubits):
                for r in range(2):
                    feature_index = group_offset + qubit * 2 + r
                    angle = np.pi * x[feature_index]
                    # Select the rotation gate from the predetermined permutation table for this group
                    rotation_gate = self.rotation_permutations[group][r]
                    rotation_gate(phi=angle, wires=[qubit])
        
        # Local Entanglement Layer 1: Ring of CNOT gates (nearest-neighbor entanglement)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        # Close the ring
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Local Entanglement Layer 2: Ring of CZ gates
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        # Close the ring
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Global Entanglement: Two successive rounds of complete graph CZ entanglement
        for _ in range(self.global_rounds):
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
