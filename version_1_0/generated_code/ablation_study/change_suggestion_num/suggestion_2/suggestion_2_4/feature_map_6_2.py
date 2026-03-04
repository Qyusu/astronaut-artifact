import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Chain Reuploading Feature Map without Cyclic Corrections.
    
    In this feature map, an 80-dimensional input vector is divided into eight sequential blocks, 
    each corresponding to a layer on a 10-qubit system. Within each layer:
      - Each qubit is rotated using an RY gate with a rotation angle equal to a fixed scaling
        factor (alpha, typically π) multiplied by the corresponding input value.
      - A uniform chain entanglement is applied via a series of CNOT gates connecting adjacent qubits
        in a unidirectional manner (from qubit 0 to qubit 9), with no cyclic connection.
    
    The overall circuit is given by:
      |Φ(x)⟩ = ∏(j=1 to 8) [ (∏(i=1 to 9) CNOT(i, i+1)) ∏(k=1 to 10) R_y(alpha · x[10(j-1)+k]) ] |0⟩^(⊗10)
    
    This design encodes the data in a fixed, non-trainable manner and promotes robust local feature mixing
    through sequential entanglement.
    """
    
    def __init__(self, n_qubits: int, n_layers: int = 8, alpha: float = np.pi) -> None:
        """Initialize the Uniform Chain Reuploading Feature Map without Cyclic Corrections.
        
        Args:
            n_qubits (int): Number of qubits (for our setting, typically 10).
            n_layers (int, optional): Number of layers to reupload the features. Default is 8.
            alpha (float, optional): Fixed scaling parameter for RY rotations. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.alpha: float = alpha
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Chain Reuploading Feature Map without Cyclic Corrections.
        
        The input feature vector 'x' is expected to have a length equal to n_qubits * n_layers (typically 80).
        For each layer:
          1. Each qubit is rotated using an RY gate with an angle equal to alpha multiplied by the corresponding
             feature value.
          2. Sequential CNOT gates are applied between adjacent qubits (from qubit 0 to qubit n_qubits-1) to create
             a chain entanglement, without any cyclic correction.
        
        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")
        
        for layer in range(self.n_layers):
            offset: int = layer * self.n_qubits
            # Apply RY rotations to each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                angle: float = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement: sequential CNOT gates connecting adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
