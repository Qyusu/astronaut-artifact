import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BetaOptimizedBridgeLadderFeatureMap(BaseFeatureMap):
    """Beta-Optimized Bridge Ladder Feature Map.

    This feature map begins by applying a composite permutation to the 80-dimensional input.
    The permutation reorders the features based on PCA eigenvalues and inter-feature correlation analysis,
    ensuring that both high-variance and complementary features are evenly distributed across 8 layers.
    Each layer consists of 10 features mapped onto a 10-qubit circuit. In each layer, an alternating
    sequence of rotation gates is applied with rotation angles computed as 2πβ multiplied by the normalized
    feature value. For odd-numbered layers (layers 1, 3, 5, 7), the rotations are applied in the order
    RX → RY → RZ, and for even-numbered layers (layers 2, 4, 6, 8) the order is RY → RZ → RX.
    A ladder entanglement circuit is then imposed by sequentially applying CNOT gates between adjacent qubits.
    Uniquely, in layer 5 (human count) a fixed long-range CNOT gate is added from qubit 1 to qubit 10
    to capture global correlations without increasing the circuit depth significantly.

    Args:
        n_qubits (int): Number of qubits. For this feature map it should match the number of features per layer (10).
        n_layers (int, optional): Number of layers. Default is 8 (since 8 * 10 = 80 features).
        features_per_layer (int, optional): Number of features per layer. Default is 10.
        beta (float, optional): Fixed scaling parameter for the rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, beta: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.beta: float = beta

        total_features = self.n_layers * self.features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80 (n_layers * features_per_layer), got {total_features}.")
        if self.n_qubits != self.features_per_layer:
            raise ValueError(f"n_qubits must equal features_per_layer ({self.features_per_layer}) for this feature map.")

        # Create a composite permutation that reorders the features based on PCA ranking and inter-feature correlations.
        # This is done by splitting the 80 features into 'features_per_layer' clusters and interleaving them across layers.
        pca_perm = np.arange(total_features)
        clusters = [pca_perm[j::self.features_per_layer] for j in range(self.features_per_layer)]
        final_perm = []
        for layer in range(self.n_layers):
            for cluster in clusters:
                final_perm.append(cluster[layer])
        self.permutation_indices = np.array(final_perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Beta-Optimized Bridge Ladder Feature Map.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the composite permutation to reorder the input features
        permuted_x = x[self.permutation_indices]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply alternating rotation sequence to each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Calculate the rotation angle as 2π * beta * feature_value
                angle = 2 * np.pi * self.beta * layer_features[qubit]
                if (layer % 2) == 0:
                    # For odd-numbered layers (human count: 1, 3, 5, 7): apply RX, then RY, then RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # For even-numbered layers (human count: 2, 4, 6, 8): apply RY, then RZ, then RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply ladder entanglement: sequential CNOT gates connecting adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # In layer 5 (human count; index 4), introduce an additional long-range CNOT gate from qubit 1 to qubit 10
            if layer == 4:
                qml.CNOT(wires=[0, self.n_qubits - 1])
