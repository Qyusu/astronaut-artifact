import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class based on the Enhanced Layered Linear Rotation with Additional R_Y design.

    In this design, the 80-dimensional PCA-reduced input is partitioned into 8 sequential groups of 10
    features each. In each layer, every qubit undergoes a sequence of three rotations:
    R_Z(π * x), then R_X(π * x), followed by R_Y(π * x), where x is the normalized feature value.
    Finally, an entanglement layer comprising adjacent CNOT gates (from qubit j to j+1) is applied
    to induce correlations among the qubits.
    
    The overall circuit is designed to be independent of the number of qubits, though it will be executed
    on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi) -> None:
        """Initialize the Seed feature map class.
        
        Args:
            n_qubits (int): number of qubits
            n_layers (int, optional): number of layers to apply. Each layer uses n_qubits features. Default is 8.
            scale (float, optional): scale factor for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data, reduced to 80 features with PCA, and then encoded
        into the quantum state through layered rotations and entanglement operations.

        Args:
            x (np.ndarray): input data, expected shape is (n_layers * n_qubits, ) i.e. (80,) if 10 qubits and 8 layers.
        """
        # Check if the input dimension matches the expected dimensions
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Partition the input x into n_layers groups
        for layer in range(self.n_layers):
            # Determine the slice for the current layer
            start_index = layer * self.n_qubits
            end_index = (layer + 1) * self.n_qubits
            layer_features = x[start_index:end_index]

            # Apply the rotation sequence on each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_value = layer_features[qubit]
                # First rotation: R_Z with angle π * feature_value
                qml.RZ(phi=self.scale * feature_value, wires=qubit)
                # Second rotation: R_X with angle π * feature_value
                qml.RX(phi=self.scale * feature_value, wires=qubit)
                # Third rotation: R_Y with angle π * feature_value
                qml.RY(phi=self.scale * feature_value, wires=qubit)

            # Apply entanglement layer using adjacent CNOT gates
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
