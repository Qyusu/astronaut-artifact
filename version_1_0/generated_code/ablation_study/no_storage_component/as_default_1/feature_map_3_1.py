import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformScalingFullCZFeatureMap(BaseFeatureMap):
    """
    Uniform Scaling Full-CZ Feature Map.

    This feature map produces a uniform and symmetric encoding of an 80-dimensional input (PCA-reduced MNIST data)
    on a 10-qubit quantum system. Initially, Hadamard gates are applied to each qubit to create an unbiased
    superposition. The normalized input, assumed to be scaled to the interval [0, 1], is divided into 8 layers
    (each containing 10 features).

    In each layer, every feature is linearly mapped to an R_y rotation angle by multiplying by a fixed scaling
    factor (default: 2π). After encoding the features with R_y gates, a full set of controlled-Z (CZ) gates is
    applied to entangle every pair of qubits, capturing global correlations.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_q) ∏_{j=1}^{8} [ (∏_{i=1}^{10} R_y(2π * x_{10(j-1)+i})) · (∏_{q<r} CZ_{q,r}) ]

    Args:
        BaseFeatureMap: The base feature map class to be extended.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi) -> None:
        """
        Initialize the Uniform Scaling Full-CZ Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Defaults to 8.
            rotation_multiplier (float, optional): Fixed scaling factor for encoding the input in R_y rotations. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Scaling Full-CZ Feature Map.

        The 80-dimensional input x is divided into 'layers' groups of 'n_qubits' features.
        The circuit applies Hadamard gates to all qubits to start in a uniform superposition,
        then, for each layer, encodes the features using R_y rotations with angles computed as
        rotation_multiplier * feature. Finally, full pairwise entanglement is achieved via CZ gates.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * layers, ). For 10 qubits and 8 layers, expected shape is (80,).
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")
        
        # Apply Hadamard gates to all qubits to prepare an unbiased superposition
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])
        
        # Process each layer
        for layer in range(self.layers):
            # Extract features for the current layer
            start_index: int = layer * self.n_qubits
            layer_features: np.ndarray = x[start_index:start_index + self.n_qubits]
            
            # Apply R_y rotations to each qubit with angle = rotation_multiplier * feature_value
            for i in range(self.n_qubits):
                angle: float = self.rotation_multiplier * layer_features[i]
                qml.RY(phi=angle, wires=[i])

            # Apply full pairwise entanglement using CZ gates
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
