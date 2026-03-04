import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SingleBridgePermutationLadderFeatureMap(BaseFeatureMap):
    """Single-Bridge Permutation Ladder Feature Map.

    This feature map applies a fixed permutation to the normalized 80-dimensional PCA input, ensuring that high-variance features
    are evenly distributed across 8 layers. The permuted input is partitioned into 8 layers, each containing 10 features,
    which are then encoded in a 10-qubit circuit via an alternating sequence of rotation gates:
      - Odd-numbered layers (1, 3, 5, 7): RX → RY → RZ,
      - Even-numbered layers (2, 4, 6, 8): RY → RZ → RX.
    After the rotations, a ladder entanglement is implemented by sequentially applying CNOT gates connecting adjacent qubits.
    In layer 4, an extra long-range CNOT gate is added to bridge qubit 1 and qubit 10 (i.e., wires [0, 9] in 0-indexing),
    capturing global correlations without overcomplicating the circuit.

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
            raise ValueError(f"For Single-Bridge Permutation Ladder Feature Map, n_qubits should equal features_per_layer ({features_per_layer}).")

        # Create a fixed permutation to distribute high-variance features evenly across the layers.
        # This permutation reshapes the 80-dimensional vector into a (features_per_layer x n_layers) matrix
        # and then transposes it to interleave features from different layers.
        self.permutation_indices = np.arange(total_features).reshape((self.features_per_layer, self.n_layers)).T.flatten()

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Single-Bridge Permutation Ladder Feature Map.
        
        The 80-dimensional input is first permuted and partitioned into 8 layers with 10 features each. In each layer, for every qubit,
        a rotation is applied with an angle computed as 2π times the corresponding feature value. The rotation order alternates:
          - Odd layers (1, 3, 5, 7): RX → RY → RZ,
          - Even layers (2, 4, 6, 8): RY → RZ → RX.
        After applying the rotations, a ladder entanglement is performed by sequential CNOT gates between adjacent qubits.
        Additionally, in layer 4 only, an extra long-range CNOT gate is applied to bridge qubit 1 and qubit 10 (0-indexed as wires [0, 9]).

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")

        # Apply the fixed permutation to evenly distribute features among layers
        permuted_x = x[self.permutation_indices]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]

            # Apply the rotation sequence for each qubit in the current layer
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                if (layer + 1) % 2 == 1:  # Odd-numbered layer: RX -> RY -> RZ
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

            # In layer 4, add an extra long-range entanglement: CNOT bridging qubit 1 and qubit 10 (0-indexed as wires [0, 9])
            if (layer + 1) == 4:
                qml.CNOT(wires=[0, self.n_qubits - 1])
