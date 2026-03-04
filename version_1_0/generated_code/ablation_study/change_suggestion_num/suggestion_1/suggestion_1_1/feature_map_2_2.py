import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridLadderRingAlternatingFeatureMap(BaseFeatureMap):
    """Hybrid Ladder-Ring Alternating Feature Map.

    This feature map partitions an 80-dimensional input (from PCA-reduced MNIST data) into 8 layers with 10 features each.
    In every layer, each of the 10 qubits is rotated using a fixed sequence of RX, RY, and RZ gates with an angle computed as 2π times the corresponding feature value.
    Following the single-qubit rotations, an entanglement operation is applied:
      - For odd layers (1, 3, 5, 7 in one-indexing), a ladder (linear chain) entanglement is applied between sequential qubits.
      - For even layers (2, 4, 6, 8), a ring entanglement is applied, which is a ladder entanglement with an additional connection linking the last qubit back to the first.

    Args:
        n_qubits (int): Number of qubits. This feature map is executed on a 10-qubit simulator.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (80 features in total).
        angle_factor (float, optional): Scaling factor for rotation angles. Default is 2 * π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Hybrid Ladder-Ring Alternating Feature Map.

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
        """Create the quantum circuit for the feature map.

        The input data x is expected to be a numpy array with shape (80,), partitioned into 8 layers of 10 features each.
        For each layer, every qubit is rotated using a fixed sequence of RX, RY, and RZ gates, with rotation angles computed as angle_factor * feature_value.
        In odd-numbered layers (based on one-indexing) a ladder entanglement (linear chain) is applied, while in even-numbered layers a ring
        entanglement is applied by connecting qubits sequentially and linking the last qubit back to the first.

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

            # Apply fixed rotation sequence (RX, RY, RZ) to each qubit
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                qml.RX(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

            # Determine which entanglement pattern to apply based on the layer index (using one-indexing)
            if (layer + 1) % 2 == 1:
                # Odd layer: Ladder entanglement (linear chain: 0-1, 1-2, ..., 8-9)
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                # Even layer: Ring entanglement (linear chain plus connection from last qubit back to first)
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                # Connect last qubit back to the first to complete the ring
                qml.CNOT(wires=[self.n_qubits - 1, 0])
