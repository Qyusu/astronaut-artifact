import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class LayeredRotationFullEntanglementFeatureMap(BaseFeatureMap):
    """Layered Rotation with Full Entanglement Feature Map.

    This feature map partitions the 80 PCA-reduced features into layers, each encoding features onto qubits using RY rotations
    (with rotation angles given by π multiplied by the feature value), followed by a fully connected entanglement layer
    using CZ gates between every pair of qubits. The design is independent of the number of qubits (provided that the total number
    of features is divisible by the number of qubits). For an input feature vector of length 80, with a 10-qubit device, 8 layers
    are applied sequentially.
    
    The circuit is given by:
    |Φ(x)⟩ = ∏ₗ [ U_entangle ( ⊗ⱼ RY(π x_{n_qubits*(l)+j} ) ) ] |0⟩
    where l runs over the layers and j over the qubits in each layer.
    
    Args:
        BaseFeatureMap: Base class for quantum feature maps
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Layered Rotation with Full Entanglement Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the layered rotation with full entanglement feature map.
        
        The input feature vector x (of shape (80,)) is partitioned into layers. Each layer applies an RY rotation on each qubit using
        angles equal to π * the respective feature value, followed by a fully connected entanglement using CZ gates between every
        pair of qubits.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        num_features: int = len(x)

        # Check that the number of features is divisible by the number of qubits
        if num_features % self.n_qubits != 0:
            raise ValueError(f"The length of the feature vector ({num_features}) must be divisible by the number of qubits ({self.n_qubits}).")

        num_layers: int = num_features // self.n_qubits

        # Loop over each layer
        for layer in range(num_layers):
            # Feature encoding: apply RY rotations on each qubit using corresponding feature values
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Full entanglement: Apply CZ gates between every pair of qubits (fully connected entanglement)
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
