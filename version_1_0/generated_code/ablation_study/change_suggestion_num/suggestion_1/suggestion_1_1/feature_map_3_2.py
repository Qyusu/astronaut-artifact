import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicLongRangeEnhancedReuploadingFeatureMap(BaseFeatureMap):
    """Dynamic Long-Range Enhanced Reuploading Feature Map.

    This feature map partitions an 80-dimensional input (PCA-reduced MNIST data) into 8 layers with 10 features each.
    Each layer maps 10 input features into a 10-qubit circuit using an alternating rotation order to diversify local feature representation:
      - For odd layers (1-indexed), an RX → RY → RZ rotation sequence is applied.
      - For even layers, a RY → RZ → RX rotation sequence is applied.
    After the rotations, two entanglement stages are applied:
      1. A ladder entanglement stage is implemented by applying sequential CNOT gates between adjacent qubits.
      2. A dynamic long-range entanglement stage is implemented by pairing qubit i with qubit i+5 (when available), linking the two halves of the circuit.

    Args:
        n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, it is executed on a 10-qubit simulator.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (for a total of 80 features).
        angle_factor (float, optional): Scaling factor for rotation angles. Default is 2 * π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Dynamic Long-Range Enhanced Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers. Default is 8.
            features_per_layer (int, optional): Number of features per layer. Default is 10.
            angle_factor (float, optional): Scaling factor for rotation angles. Default is 2 * π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.angle_factor: float = angle_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dynamic Long-Range Enhanced Reuploading Feature Map.

        The input data x is expected to be a numpy array of shape (n_layers * features_per_layer,), i.e. (80,).
        It is partitioned into 8 layers. In each layer, a fixed sequence of rotation gates is applied to each qubit, with alternating
        orders for odd and even layers to break symmetry. Subsequently, a two-stage entanglement is performed:
          1. Ladder entanglement: sequential CNOT gates connect adjacent qubits.
          2. Dynamic long-range entanglement: CNOT gates pair qubit i with qubit i+5 (when available), linking distinct circuit regions.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, but got {x.shape[0]}.")

        # Process each layer of the feature map
        for layer in range(self.n_layers):
            start = layer * self.features_per_layer
            end = (layer + 1) * self.features_per_layer
            layer_features = x[start:end]

            # Apply rotations with an alternating order based on layer parity (using 1-indexed layer count)
            if (layer + 1) % 2 == 1:
                # Odd layer: RX -> RY -> RZ
                for qubit in range(self.n_qubits):
                    angle = self.angle_factor * layer_features[qubit]
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            else:
                # Even layer: RY -> RZ -> RX
                for qubit in range(self.n_qubits):
                    angle = self.angle_factor * layer_features[qubit]
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # First entanglement stage: Ladder entanglement (sequential CNOTs between adjacent qubits)
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # Second entanglement stage: Dynamic long-range entanglement (pairing qubit i with qubit i+5)
            # Only perform this if there are enough qubits (i.e., n_qubits > 5)
            if self.n_qubits > 5:
                for i in range(self.n_qubits - 5):
                    qml.CNOT(wires=[i, i + 5])
