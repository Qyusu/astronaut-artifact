import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedUniformChainReuploadingFeatureMap(BaseFeatureMap):
    """Simplified Uniform Chain Reuploading Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential blocks of 10 features.
    For each block, each of the 10 qubits is rotated via an R_y gate with an angle given by (alpha * π * x),
    where alpha is a uniform scaling factor applied to every block. After the rotations in each layer,
    a simple chain entanglement is implemented using sequential CNOT gates connecting adjacent qubits
    (from qubit 0 to 1, 1 to 2, ..., 8 to 9). Finally, a global chain entanglement layer is applied
    after processing all layers to further enhance global correlations.

    The overall quantum circuit is given by:
      |Φ(x)⟩ = U_global ⋅ ∏₍ⱼ₌₁₎⁸ [ (∏₍ᵢ₌₁₎⁹ CNOT(i, i+1)) ⋅ (∏₍ᵢ₌₁₎¹⁰ R_y(α π ⋅ x₍₁₀(j-1)+i₎)) ] |0⟩^(⊗10)

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). Default is 8.
      - alpha (float): Uniform scaling factor for the R_y rotations. Default is 1.0.
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha: float = 1.0) -> None:
        """Initialize the Simplified Uniform Chain Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            alpha (float): Uniform scaling factor for the R_y rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Simplified Uniform Chain Reuploading Feature Map.
        
        The input x is expected to be an 80-dimensional vector (8 layers × 10 qubits).
        For each layer, each qubit is rotated using an R_y gate with an angle computed as:
            angle = alpha * π * x_feature
        where x_feature is the corresponding feature from the current block. After the rotations,
        a chain entanglement is applied using sequential CNOT gates between adjacent qubits.
        Finally, a global chain entanglement layer is applied across all qubits.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each layer (block of 10 features)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Apply R_y rotations for the current layer
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply chain entanglement for the current layer: sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply final global chain entanglement across all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
