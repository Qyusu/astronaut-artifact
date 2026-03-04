import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SelectiveBridgeEnhancedAlternatingPermutationFeatureMap(BaseFeatureMap):
    """Selective Bridge Enhanced Alternating Permutation Feature Map.

    This feature map first applies a fixed permutation to the 80-dimensional, normalized input data in order to evenly
    distribute high-variance components across the layers. The permuted vector is then partitioned into 8 layers with 10
    features each. For each layer, qubits are rotated using an alternating sequence: odd layers implement RX → RY → RZ,
    while even layers use RY → RZ → RX, where each rotation angle is computed as 2π times the corresponding permuted
    feature. Following the rotations in every layer, a ladder entanglement is performed via sequential CNOT gates connecting
    adjacent qubits. Additionally, in layers 3 and 7 (1-indexed), a fixed long-range entanglement—a CNOT gate connecting
    qubit 2 and qubit 9 (implemented as wires [1, 8] in 0-indexing)—is applied to capture global correlations.

    Args:
        n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, it is executed on a
                        10-qubit simulator.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (total features = 80).
        angle_factor (float, optional): Scaling factor for the rotation angles. Default is 2π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Selective Bridge Enhanced Alternating Permutation Feature Map.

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

        total_features = self.n_layers * self.features_per_layer
        if total_features != 80:
            raise ValueError(f"Total features must be 80, but got {total_features} (n_layers * features_per_layer).")

        # Construct a fixed permutation to evenly distribute high-variance components across layers.
        # Assuming the input features are originally ordered (e.g., descending PCA variance), we reshape and transpose
        # to interleave features from different segments. For 80 features arranged as 8 layers of 10 features each,
        # the permutation is defined as follows:
        #    permutation_indices = np.arange(80).reshape((features_per_layer, n_layers)).T.flatten()
        # This ensures that features from the top of the original ordering are spread across all layers.
        self.permutation_indices = np.arange(total_features).reshape((self.features_per_layer, self.n_layers)).T.flatten()

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Selective Bridge Enhanced Alternating Permutation Feature Map.

        The input data (80-dimensional, normalized vector) is first permuted using a fixed permutation and then partitioned into
        8 layers, each with 10 features. In every layer, an alternating rotation sequence is applied on the qubits:
            - Odd layers (1, 3, 5, 7): RX → RY → RZ
            - Even layers (2, 4, 6, 8): RY → RZ → RX
        Each rotation angle is computed as 2π multiplied by the corresponding feature value.
        After the rotations, a ladder entanglement is applied via sequential CNOT gates connecting adjacent qubits.
        Additionally, for layers 3 and 7 (1-indexed), a fixed long-range entanglement (CNOT from qubit 2 to qubit 9)
        is applied to efficiently capture global correlations.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the fixed permutation to the input features
        permuted_x = x[self.permutation_indices]

        # Process the permuted input in layers
        for layer in range(self.n_layers):
            # Determine the feature slice for the current layer
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply the alternating rotation sequence for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the rotation angle (2π * normalized feature value)
                angle = self.angle_factor * layer_features[qubit]
                if (layer + 1) % 2 == 1:  # Odd layers: RX -> RY -> RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # Even layers: RY -> RZ -> RX
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply standard ladder entanglement: sequential CNOT gates connecting adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # Selectively apply a long-range bridge entanglement only for layers 3 and 7 (1-indexed).
            # In these layers, a CNOT gate connecting qubit 2 and qubit 9 is applied. Considering 0-indexing,
            # qubit 2 corresponds to wire 1 and qubit 9 corresponds to wire 8.
            if (layer + 1) in [3, 7]:
                qml.CNOT(wires=[1, 8])
