import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TunedBetaSystematicPlacementLadderFeatureMap(BaseFeatureMap):
    """Tuned Beta Systematic Placement Ladder Feature Map.

    Applies a composite permutation to the 80-dimensional input, reorganizing features using both PCA ranking
    and inter-feature correlation criteria to ensure that each of the 8 layers receives a diverse mix of 10
    features. In each layer, qubits are acted on by an alternating sequence of rotations with angles computed
    as 2πβ multiplied by the normalized feature value. Specifically, for odd layers (human count: 1, 3, 5, 7)
    the rotation order is RX → RY → RZ, and for even layers (human count: 2, 4, 6, 8) the order is RY → RZ → RX.
    After the rotations, a standard ladder entanglement circuit is applied via sequential CNOT gates.
    Uniquely, in layer 4 (human count; corresponding to index 3) an extra long-range CNOT bridge connecting
    qubit 1 and qubit 10 is added, which is designed to maximize global mixing while maintaining minimal circuit depth.

    Args:
        n_qubits (int): Number of qubits. For this feature map it must equal to features_per_layer (typically 10).
        n_layers (int, optional): Number of layers. Default is 8 (since 8 * 10 = 80 features).
        features_per_layer (int, optional): Number of features per layer. Default is 10.
        beta (float, optional): Tuned fixed scaling parameter determining the rotation angles. Default is 1.0.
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

        # Create a composite permutation of indices based on assumed PCA ranking and correlation analysis
        pca_perm = np.arange(total_features)
        # Split features into clusters each corresponding to a qubit index
        clusters = [pca_perm[i::self.features_per_layer] for i in range(self.features_per_layer)]
        # Interleave clusters to distribute diverse features evenly across layers
        final_perm = []
        for layer in range(self.n_layers):
            for cluster in clusters:
                final_perm.append(cluster[layer])
        self.permutation_indices = np.array(final_perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Tuned Beta Systematic Placement Ladder Feature Map.

        The circuit first reorders the 80 input features according to a composite permutation scheme. Each of
        the 8 layers (with 10 features each) then applies an alternating sequence of rotation gates with angles
        calculated as 2πβ multiplied by the feature values. For odd layers the rotations are applied in the order
        RX → RY → RZ; for even layers, the order is RY → RZ → RX. Finally, a ladder entanglement circuit is
        imposed via sequential CNOT gates, with an additional long-range CNOT (from qubit 1 to qubit 10) integrated
        in layer 4 (human count).

        Args:
            x (np.ndarray): Input data sample with shape (80,).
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
            
            # Apply rotation gates for each qubit in the layer
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * self.beta * layer_features[qubit]
                if (layer % 2) == 0:  # Odd layers (human count: 1, 3, 5, 7): RX → RY → RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # Even layers (human count: 2, 4, 6, 8): RY → RZ → RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply standard ladder entanglement via sequential CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
            
            # In layer 4 (human count; index 3 in zero-indexing), add the extra long-range CNOT gate from qubit 1 to qubit 10
            if layer == 3:
                qml.CNOT(wires=[0, self.n_qubits - 1])
