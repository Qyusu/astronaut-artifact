import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedAlternatingLadderReuploadingFeatureMap(BaseFeatureMap):
    """Refined Alternating Ladder Reuploading Feature Map.

    This feature map partitions an 80-dimensional input (PCA-reduced MNIST data) into 8 layers, where each layer encodes 10 features
    into a 10-qubit circuit. For odd-numbered layers (1-indexed), an RX–RY–RZ rotation sequence is used. For even-numbered layers,
    an RY–RZ–RX sequence is employed. Following the rotation gates in each layer, a ladder entanglement is applied using sequential
    CNOT gates connecting adjacent qubits (from qubit 0 to qubit 9). The overall unitary operation is built by composing these layers,
    and the quantum kernel is computed as the squared inner product of the resulting states.

    Args:
        n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, it is executed on a 10-qubit simulator.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (for a total of 80 features).
        angle_factor (float, optional): Scaling factor for rotation angles. Default is 2 * π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Refined Alternating Ladder Reuploading Feature Map.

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
        """Create the quantum circuit for the Refined Alternating Ladder Reuploading Feature Map.

        The input data x is expected to be a numpy array of shape (n_layers * features_per_layer,), i.e. (80,).
        It is partitioned into 8 layers. In each layer, a fixed sequence of rotation gates is applied to each qubit:
          - For odd layers (1-indexed), an RX → RY → RZ rotation sequence is applied.
          - For even layers, an RY → RZ → RX rotation sequence is applied.
        Following the rotations, ladder entanglement is implemented by sequential CNOT gates connecting adjacent qubits (from qubit 0 to qubit n_qubits-1).

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, but got {x.shape[0]}.")

        # Process each layer
        for layer in range(self.n_layers):
            start_index = layer * self.features_per_layer
            end_index = (layer + 1) * self.features_per_layer
            layer_features = x[start_index:end_index]

            # Apply rotations based on the layer parity (1-indexed):
            # Odd layers: RX -> RY -> RZ
            # Even layers: RY -> RZ -> RX
            if (layer + 1) % 2 == 1:
                for qubit in range(self.n_qubits):
                    angle = self.angle_factor * layer_features[qubit]
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            else:
                for qubit in range(self.n_qubits):
                    angle = self.angle_factor * layer_features[qubit]
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Ladder entanglement: sequential CNOTs connecting adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
