import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationIntegratedLadderBridgeFeatureMap(BaseFeatureMap):
    """Permutation-Integrated Ladder-Bridge Feature Map.

    This feature map applies a fixed permutation to the 80-dimensional PCA-reduced data to evenly distribute high-variance features
    across 8 layers. The permuted vector is partitioned into 8 layers of 10 features each. For each layer, an alternating rotation
    sequence is applied: odd layers use RX–RY–RZ, while even layers employ RY–RZ–RX, with each rotation angle computed as 2π times
    the corresponding permuted feature value. Following the rotations, a two-stage entanglement is performed. First, a ladder
    entanglement (via sequential CNOT gates between adjacent qubits) is applied. Then, a fixed long-range bridge entanglement
    (a CNOT from the first qubit to the last qubit) is executed to capture global correlations.

    Args:
        n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, it is executed on a 10-qubit simulator.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (total features = 80).
        angle_factor (float, optional): Scaling factor for the rotation angles. Default is 2π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Permutation-Integrated Ladder-Bridge Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers. Default is 8.
            features_per_layer (int, optional): Number of features per layer. Default is 10.
            angle_factor (float, optional): Rotation angle scaling factor. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.angle_factor: float = angle_factor
        total_features = n_layers * features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80, got {total_features}.")
        
        # Create a fixed permutation to evenly distribute features across layers.
        # This permutation is constructed by reshaping the feature indices into a (features_per_layer x n_layers) matrix,
        # transposing it, and then flattening it into a 1D array. For example, for 80 features (10x8), the permutation will be:
        # [0, 8, 16, ..., 72, 1, 9, 17, ..., 73, ..., 7, 15, 23, ..., 79]
        self.permutation_indices = np.arange(total_features).reshape((features_per_layer, n_layers)).T.flatten()

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Permutation-Integrated Ladder-Bridge Feature Map.

        The input data is first permuted using a fixed permutation matrix to distribute high-variance features evenly.
        The permuted vector is split into 8 layers of 10 features each. In each layer, an alternating rotation block is applied
        on the qubits: odd layers apply the RX → RY → RZ sequence, while even layers apply the RY → RZ → RX sequence, with
        rotation angles given by 2π multiplied by the corresponding feature value. Finally, a two-stage entanglement is performed
        that consists of a ladder entanglement (sequential CNOT gates between adjacent qubits) followed by a long-range bridge
        entanglement (a CNOT from the first qubit to the last qubit).

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the fixed permutation to the input features
        permuted_x = x[self.permutation_indices]

        # Process the permuted input in layers
        for layer in range(self.n_layers):
            # Partition features for the current layer
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply the alternating rotation sequence on each qubit in the layer
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                if (layer + 1) % 2 == 1:  # Odd layers: RX -> RY -> RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # Even layers: RY -> RZ -> RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply two-stage entanglement:
            # Stage 1: Ladder entanglement using sequential CNOT gates between adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # Stage 2: Bridge entanglement - a fixed long-range CNOT from the first qubit to the last qubit
            qml.CNOT(wires=[0, self.n_qubits - 1])
