import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Progressive Scaling with Mid-Circuit All-to-All and Final Global All-to-All Entanglement Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced input into eight sequential blocks, each corresponding to a reuploading layer
    on a 10-qubit quantum state. In each layer, RY rotations are applied with a scaling factor defined as
        s_j = π × (1 + δ × (j))
    where j is the 0-indexed layer (corresponding to j+1 in one-indexed notation) and δ is a fixed parameter (default 0.05).
    Immediately after the rotation layer, a chain entanglement is applied using successive CNOT gates between adjacent qubits.
    After processing the first 4 layers, a mid-circuit global entanglement is induced by applying CZ gates between every pair of qubits (all-to-all connectivity).
    Similarly, after completing the remaining 4 layers, a final global entanglement layer is applied using CZ gates between every pair of qubits.

    This design ensures robust local and global feature mixing while progressively scaling the phase contributions across layers.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, delta: float = 0.05, scale: float = np.pi) -> None:
        """Initialize the Progressive Scaling with Mid-Circuit All-to-All and Final Global Global All-to-All Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (expected to be 10 for this implementation).
            n_layers (int, optional): Total number of layers; default is 8.
            delta (float, optional): Scaling parameter for the rotation angles; default is 0.05.
            scale (float, optional): Base scaling factor for the rotations (multiplied by π); default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.delta: float = delta
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The input x is an 80-dimensional vector (n_qubits * n_layers), partitioned into eight sequential blocks.
        For each layer (indexed 0 to 7 corresponding to j+1 in one-indexed notation):
          1. Apply RY rotations on each qubit with an angle given by:
                angle = scale * (1 + delta * j) * x_feature
          2. Followed by chain entanglement via CNOT gates between adjacent qubits.
        After the first 4 layers (layers 0 to 3), a mid-circuit global entanglement is applied using CZ gates between every
        pair of qubits. After the remaining 4 layers (layers 4 to 7), a final global entanglement is applied similarly.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * n_layers,).
        """
        expected_features = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match the expected {expected_features}.")

        # Process the first 4 layers (layers 0 to 3)
        for j in range(0, 4):
            offset = j * self.n_qubits
            # Apply RY rotations to each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index = offset + qubit
                angle = self.scale * (1 + self.delta * j) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement using successive CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply mid-circuit global (all-to-all) entanglement using CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Process the remaining 4 layers (layers 4 to 7)
        for j in range(4, self.n_layers):
            offset = j * self.n_qubits
            # Apply RY rotations to each qubit in the layer with the progressive scaling factor
            for qubit in range(self.n_qubits):
                feature_index = offset + qubit
                angle = self.scale * (1 + self.delta * j) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement using successive CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply final global (all-to-all) entanglement using CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
