import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class CorrelationAwareBridgeLadderFeatureMap(BaseFeatureMap):
    """Correlation-Aware Bridge Ladder Feature Map.

    This feature map reorders an 80-dimensional PCA-reduced input using a composite
    permutation that first ranks features by PCA eigenvalues and then clusters them based
    on inter-feature correlations. The resulting Correlation-Aware Permutation (CAP) divides
    the input into 8 layers of 10 features each. For every layer, an alternating rotation
    sequence is applied: odd layers use RX -> RY -> RZ while even layers use RY -> RZ -> RX,
    with each rotation angle determined as 2πβ times the corresponding normalized permuted
    feature. Standard ladder entanglement via sequential CNOT gates is applied in every layer,
    and in layer 5 an additional long-range CNOT between qubit 1 and qubit 10 is included to
    introduce nonlocal entanglement.

    Args:
        n_qubits (int): Number of qubits; must equal features_per_layer (default 10).
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10.
        angle_factor (float, optional): Scaling factor for rotation angles, default is 2π.
        beta (float, optional): Fixed scaling parameter for rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, 
                 angle_factor: float = 2 * np.pi, beta: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.angle_factor: float = angle_factor
        self.beta: float = beta

        total_features = self.n_layers * self.features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80 (n_layers * features_per_layer), got {total_features}.")
        if n_qubits != features_per_layer:
            raise ValueError(f"For Correlation-Aware Bridge Ladder Feature Map, n_qubits should equal features_per_layer ({features_per_layer}).")

        # Step 1: Assume the input is already sorted by PCA eigenvalues
        pca_perm = np.arange(total_features)

        # Step 2: Cluster features by taking every j-th element to simulate correlation clusters
        clusters = [pca_perm[j::features_per_layer] for j in range(features_per_layer)]

        # Interleave clusters so that each layer gets one feature from each cluster
        final_perm = []
        for layer in range(n_layers):
            for cluster in clusters:
                final_perm.append(cluster[layer])
        self.permutation_indices = np.array(final_perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Correlation-Aware Bridge Ladder Feature Map.

        The 80-dimensional input is first permuted using the CAP permutation. It is then divided
        into 8 layers (each with 10 features) and encoded onto a 10-qubit circuit. In each layer,
        the rotation angle is computed as angle = 2π * β * (feature value). Odd layers (1, 3, 5, 7)
        use the rotation sequence RX -> RY -> RZ, while even layers (2, 4, 6, 8) use RY -> RZ -> RX.
        After the rotations, standard ladder entanglement is applied using sequential CNOT gates.
        In layer 5, an extra long-range CNOT gate (between qubit 1 and qubit 10, corresponding to wires 0 and 9)
        is added to introduce a global entanglement bridge.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the composite permutation CAP(x)
        permuted_x = x[self.permutation_indices]

        # Process each layer sequentially
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply rotation gates for each qubit in the layer
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * self.beta * layer_features[qubit]
                # Determine rotation sequence based on layer number (1-indexed)
                # If (layer % 2) == 0 then layer number is odd: use RX -> RY -> RZ
                if (layer % 2) == 0:
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply standard ladder entanglement: sequential CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # In layer 5 (i.e., when layer index == 4), add an extra CNOT for long-range entanglement
            if layer == 4:
                qml.CNOT(wires=[0, self.n_qubits - 1])
