import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BridgeEnhancedAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Bridge-Enhanced Alternating Reuploading Feature Map.

    This feature map partitions an 80-dimensional input (from PCA-reduced MNIST data) into 8 layers with 10 features each.
    In each layer, a sequence of rotation gates is applied to each qubit with alternating gate order to break symmetry:
      - For odd layers (using one-indexing), an RX–RY–RZ sequence is applied.
      - For even layers, an RY–RZ–RX sequence is applied.
    Afterwards, a ladder entanglement pattern is applied by connecting adjacent qubits via CNOT gates, and a bridging CNOT
    is then applied between the first and last qubits to capture long-range correlations.

    Args:
        n_qubits (int): Number of qubits. Although the design is independent of the qubit count, it is executed on a 10-qubit simulator.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (80 features in total).
        angle_factor (float, optional): Scaling factor for rotation angles. Default is 2 * π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Bridge-Enhanced Alternating Reuploading Feature Map.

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
        """Create the quantum circuit for the Bridge-Enhanced Alternating Reuploading Feature Map.

        The input data x is expected to be a numpy array of shape (n_layers * features_per_layer, ) i.e. (80,).
        It is partitioned into 8 layers. In each layer, a fixed sequence of rotation gates is applied to each of the 10 qubits.
        The sequence alternates between odd layers (RX, RY, RZ) and even layers (RY, RZ, RX).
        After the rotations, ladder entanglement is implemented by applying CNOT gates between adjacent qubits,
        followed by an additional CNOT gate (bridge) connecting the first and last qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, but got {x.shape[0]}.")

        # Loop over each layer
        for layer in range(self.n_layers):
            start = layer * self.features_per_layer
            end = (layer + 1) * self.features_per_layer
            layer_features = x[start:end]

            # Apply rotation gates with alternating sequences based on layer parity (1-indexed)
            if (layer + 1) % 2 == 1:
                # Odd layer: RX -> RY -> RZ for each qubit
                for qubit in range(self.n_qubits):
                    angle = self.angle_factor * layer_features[qubit]
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            else:
                # Even layer: RY -> RZ -> RX for each qubit
                for qubit in range(self.n_qubits):
                    angle = self.angle_factor * layer_features[qubit]
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Ladder entanglement: apply CNOTs between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            # Bridge entanglement: add an extra CNOT between the first and last qubits
            qml.CNOT(wires=[0, self.n_qubits - 1])
