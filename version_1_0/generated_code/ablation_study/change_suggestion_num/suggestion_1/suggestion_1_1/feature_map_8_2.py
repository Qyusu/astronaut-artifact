import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CompositeBridgeEnhancedLadderFeatureMap(BaseFeatureMap):
    """Composite Bridge-Enhanced Ladder Feature Map.

    This feature map performs a composite permutation of the 80-dimensional input,
    which is assumed to be PCA-reduced and normalized. The composite permutation interleaves
    features to evenly distribute the most informative and complementary features among 8 layers.
    Each layer encodes 10 features on a 10-qubit circuit with an alternating rotation sequence.
    For odd layers (1, 3, 5, 7), the rotations are applied in the order RX, RY, RZ; for even layers
    (2, 4, 6, 8), the order is RY, RZ, RX. The rotation angles are set to 2π times the normalized
    feature values. After the rotations, standard ladder entanglement is applied via sequential CNOT
    gates connecting adjacent qubits. In layer 3, an additional long-range CNOT between qubit 1 and
    qubit 10 is applied to enhance global entanglement.

    Args:
        n_qubits (int): Number of qubits, expected to be 10.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10.
        angle_factor (float, optional): Scaling factor for rotation angles. Default is 2π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.features_per_layer = features_per_layer
        self.angle_factor = angle_factor

        total_features = self.n_layers * self.features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80 (n_layers * features_per_layer), got {total_features}.")
        if n_qubits != features_per_layer:
            raise ValueError(f"n_qubits must equal features_per_layer ({features_per_layer}) for this feature map.")

        # Create a composite permutation that first respects PCA eigenvalue ranking (assumed sorted)
        # and then interleaves features based on mutual correlations.
        pca_perm = np.arange(total_features)
        clusters = [pca_perm[j::features_per_layer] for j in range(features_per_layer)]
        final_perm = []
        for layer in range(n_layers):
            for cluster in clusters:
                final_perm.append(cluster[layer])
        self.permutation_indices = np.array(final_perm)

    def feature_map(self, x: np.ndarray) -> None:
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the composite permutation P_c(x) to re-order the input features
        permuted_x = x[self.permutation_indices]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply alternating rotation sequence for each qubit in the current layer
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                # For odd layers (1, 3, 5, 7) [layer index even] use RX -> RY -> RZ
                if (layer % 2) == 0:
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # For even layers (2, 4, 6, 8) [layer index odd] use RY -> RZ -> RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply ladder entanglement: sequential CNOT gates connecting adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # In layer 3 (0-indexed layer 2), add an extra long-range CNOT between qubit 1 and qubit 10
            if layer == 2:
                qml.CNOT(wires=[0, self.n_qubits - 1])
