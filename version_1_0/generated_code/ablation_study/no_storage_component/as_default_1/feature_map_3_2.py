import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisUniformFullEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Axis Uniform Full Entanglement Feature Map.

    This feature map initializes all qubits in an unbiased superposition using Hadamard gates. The 80-dimensional
    PCA-reduced input is divided into 8 layers, each containing 10 features. In every layer, each feature is first
    encoded with an R_y rotation and then re-encoded with an R_z rotation; both rotations use a fixed scaling
    factor of 2π to fully exploit the periodicity of the quantum gates and capture complementary representations
    from dual rotational axes. Following the dual rotations, full pairwise entanglement is implemented via
    controlled-Z (CZ) gates between every pair of qubits, integrating the local feature encodings into a globally
    correlated quantum state.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_q) ∏_{j=1}^{8} \Big( \prod_{i=1}^{10} [ R_y(2π * x_{10(j-1)+i}) · R_z(2π * x_{10(j-1)+i}) ] · \prod_{q<r} CZ_{q,r} \Big)

    Args:
        BaseFeatureMap: The base feature map class that is extended.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi) -> None:
        """
        Initialize the Dual-Axis Uniform Full Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Defaults to 8.
            rotation_multiplier (float, optional): Fixed scaling factor for encoding the input in rotations.
                Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Axis Uniform Full Entanglement Feature Map.

        The 80-dimensional input x is divided into 'layers' groups of 'n_qubits' features. The circuit proceeds as follows:
          1. Apply Hadamard gates to all qubits to create an unbiased superposition.
          2. For each layer, for each qubit i:
             - Apply an R_y rotation with angle = rotation_multiplier * x_feature
             - Apply an R_z rotation with the same angle.
          3. After the rotations in each layer, apply full pairwise entanglement via CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * layers, ). For 10 qubits and 8 layers, expected shape is (80,).
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Step 1: Apply Hadamard gates to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Step 2: Process each layer
        for layer in range(self.layers):
            start_index: int = layer * self.n_qubits
            layer_features = x[start_index:start_index + self.n_qubits]
            
            # For each qubit in the layer, apply R_y and R_z rotations using the fixed scaling factor
            for i in range(self.n_qubits):
                angle: float = self.rotation_multiplier * layer_features[i]
                qml.RY(phi=angle, wires=[i])
                qml.RZ(phi=angle, wires=[i])
            
            # Step 3: Apply full pairwise entanglement using CZ gates
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
