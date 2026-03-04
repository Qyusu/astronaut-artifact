import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class EnhancedAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Enhanced Alternating Reuploading Feature Map.

    This feature map partitions an 80-dimensional input into 8 layers of 10 features each. In each layer,
    every qubit (assumed to be 10 qubits for the simulator) undergoes a sequence of three rotation gates. 
    For odd-numbered layers (1, 3, ...), the rotation sequence is RX-RY-RZ, while for even-numbered layers (2, 4, ...), 
    the sequence is RY-RZ-RX. Following the rotations, a ladder entanglement is applied between sequential pairs of qubits.
    In odd layers the entanglement is applied in increasing order (0-1, 1-2, …, 8-9) and in even layers the order is reversed.
    This alternating scheme enhances non-commutativity and avoids symmetry that could limit expressivity.

    Args:
        n_qubits (int): Number of qubits. For this feature map, it is expected to be 10.
        n_layers (int, optional): Number of layers from input partitioning. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (80 features in total).
        angle_factor (float, optional): Factor to scale the rotation angles. Default is 2*pi.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Enhanced Alternating Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers. Default is 8.
            features_per_layer (int, optional): Features to be encoded per layer. Default is 10.
            angle_factor (float, optional): Scaling factor for rotation angles. Default is 2*pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.angle_factor: float = angle_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        The input x is assumed to be an 80-dimensional numpy array (obtained by PCA reduction),
        partitioned into 8 layers of 10 features each. For each layer, every qubit undergoes a series
        of three rotation gates with the rotation angles given by angle_factor * feature_value. 
        The order of rotations alternates between layers (RX-RY-RZ for odd layers and RY-RZ-RX for even layers).
        Afterwards, a ladder entanglement is applied between adjacent qubits with the entanglement order
        reversed for even layers to enhance non-commutativity.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Validate the input dimension
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features.")

        # Loop over each layer
        for layer in range(self.n_layers):
            # Extract the features for the current layer
            start = layer * self.features_per_layer
            end = (layer + 1) * self.features_per_layer
            layer_features = x[start:end]

            # Apply rotation gates on each qubit based on the feature value
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                # For odd-numbered layers (1, 3, 5, ... => layer indices 0, 2, ...): RX-RY-RZ
                if layer % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                # For even-numbered layers (2, 4, 6, ... => layer indices 1, 3, ...): RY-RZ-RX
                else:
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply ladder entanglement between sequential qubits
            if layer % 2 == 0:
                # For odd layers, apply entanglement in increasing order: 0-1, 1-2, ..., 8-9
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                # For even layers, apply entanglement in reversed order: 8-9, 7-8, ..., 0-1
                for q in range(self.n_qubits - 1, 0, -1):
                    qml.CNOT(wires=[q - 1, q])
