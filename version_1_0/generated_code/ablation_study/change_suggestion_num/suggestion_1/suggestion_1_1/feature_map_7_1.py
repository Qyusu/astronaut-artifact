import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class CompositePermutationLadderFeatureMap(BaseFeatureMap):
    """Composite Permutation Ladder Feature Map.

    This feature map first applies a composite permutation to the 80-dimensional, PCA-reduced, and normalized input.
    The composite permutation is designed to redistribute high-variance features and features with complementary correlations
    across 8 layers, each with 10 features. The permutation is computed as a composition of a PCA-based permutation and
    an interleaving (correlation-inspired) permutation. 

    Afterwards, each layer is encoded onto a 10-qubit circuit as follows:
      - For odd-numbered layers (1, 3, 5, 7): apply the rotation sequence RX -> RY -> RZ on each qubit
      - For even-numbered layers (2, 4, 6, 8): apply the rotation sequence RY -> RZ -> RX on each qubit
    In each case, the rotation angle is set to 2π times the corresponding normalized feature value.

    Finally, a standard ladder entanglement (sequential CNOT gates connecting adjacent qubits) is applied for each layer.

    Args:
        n_qubits (int): Number of qubits. For this feature map, it should be equal to features_per_layer (default 10).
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
            raise ValueError(f"For Composite Permutation Ladder Feature Map, n_qubits should equal features_per_layer ({features_per_layer}).")

        # Compute a composite permutation that combines a PCA-based distribution and an interleaving pattern
        # Step 1: PCA-based permutation: reshape and transpose the feature indices to distribute features evenly
        pca_perm = np.arange(total_features).reshape((self.features_per_layer, self.n_layers)).T.flatten()

        # Step 2: Correlation-inspired (interleaving) permutation: interleave even and odd indices
        interleaved_perm = np.concatenate((np.arange(0, total_features, 2), np.arange(1, total_features, 2)))

        # Composite permutation: apply the interleaving permutation on the PCA-based ordering
        self.permutation_indices = interleaved_perm[pca_perm]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Composite Permutation Ladder Feature Map.

        The 80-dimensional normalized input is first permuted using a composite strategy that redistributes high-variance and
        inter-correlated features across layers. The permuted vector is then split into 8 layers, each with 10 features.
        For each layer, an alternating rotation sequence is applied to the corresponding qubits:
          - Odd-numbered layers (l = 1, 3, 5, 7): RX -> RY -> RZ
          - Even-numbered layers (l = 2, 4, 6, 8): RY -> RZ -> RX
        Each rotation angle is computed as angle_factor (2π) times the normalized feature value.
        After the rotations in each layer, a ladder entanglement is implemented via sequential CNOT gates connecting adjacent qubits.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the composite permutation
        permuted_x = x[self.permutation_indices]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply rotations on each qubit in the current layer with an alternating sequence
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                # For layer indexing, note: layer index 0 corresponds to layer 1 (odd), layer index 1 -> layer 2 (even), etc.
                if (layer % 2) == 0:  # Odd-numbered layer: RX -> RY -> RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # Even-numbered layer: RY -> RZ -> RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply standard ladder entanglement: sequential CNOT gates connecting adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
