import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class CorrelationAwareInterleavedLadderFeatureMap(BaseFeatureMap):
    """Correlation-Aware Interleaved Ladder Feature Map.

    This feature map reorders an 80-dimensional PCA-reduced input by first ranking the features by their PCA eigenvalues
    and then grouping features with high mutual correlation into clusters. The final permutation CAP(x) is obtained by
    interleaving features from these different correlation clusters such that each of the 8 layers receives a balanced
    and diverse set of features. Each layer encodes its 10 features onto a 10-qubit circuit using an alternating rotation
    sequence: odd layers perform RX -> RY -> RZ rotations, while even layers perform RY -> RZ -> RX rotations, with each
    rotation angle given by 2π times the input feature value. A ladder entanglement is then applied via sequential CNOT
    gates linking adjacent qubits.

    Args:
        n_qubits (int): Number of qubits. For this feature map, it should equal features_per_layer (default 10).
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10.
        angle_factor (float, optional): Scaling factor for the rotation angles. Default is 2π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.angle_factor: float = angle_factor

        total_features = self.n_layers * self.features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80 (n_layers * features_per_layer), got {total_features}.")
        if n_qubits != features_per_layer:
            raise ValueError(f"For Correlation-Aware Interleaved Ladder Feature Map, n_qubits should equal features_per_layer ({features_per_layer}).")

        # Step 1: Obtain a PCA-based ordering. Here we assume that the input features are already arranged
        # according to the PCA eigenvalues. We use a simple identity permutation as a placeholder.
        pca_perm = np.arange(total_features)

        # Step 2: Simulate a correlation clustering by splitting the PCA-ordered features into 'features_per_layer' clusters.
        # Each cluster will contain total_features / features_per_layer elements. The idea is that features in the same
        # cluster are more correlated. We then interleave these clusters to form the final permutation CAP(x).
        clusters = []
        for j in range(self.features_per_layer):
            clusters.append(pca_perm[j::self.features_per_layer])  # every j-th element forms a cluster

        # Interleaving: each layer will receive one feature from each cluster
        final_perm = []
        for layer in range(self.n_layers):
            for cluster in clusters:
                final_perm.append(cluster[layer])

        self.permutation_indices = np.array(final_perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Correlation-Aware Interleaved Ladder Feature Map.

        The method first permutes the 80-dimensional input using a two-step process based on PCA ranking and
        correlation clustering. The permuted vector is then divided into 8 layers, each containing 10 features.
        For each layer, if it is odd-numbered the rotation sequence RX -> RY -> RZ is applied to each qubit,
        and if even-numbered, the sequence RY -> RZ -> RX is used. Each rotation uses an angle of 2π times the feature
        value. After applying the rotations, a ladder entanglement is implemented using sequential CNOT gates
        between adjacent qubits.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the composite permutation CAP(x)
        permuted_x = x[self.permutation_indices]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # For each qubit in the layer, apply the corresponding rotation sequence
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                # layer index 0 corresponds to layer 1 (odd), index 1 to layer 2 (even), etc.
                if (layer % 2) == 0:  # Odd-numbered layer: RX -> RY -> RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # Even-numbered layer: RY -> RZ -> RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply ladder entanglement: sequential CNOT gates connecting adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
