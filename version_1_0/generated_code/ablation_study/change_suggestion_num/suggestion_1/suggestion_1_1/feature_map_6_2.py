import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PermutationEnhancedStandardLadderFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Standard Ladder Feature Map.

    This feature map applies a fixed permutation to the 80-dimensional, PCA-reduced, and normalized input.
    The permutation redistributes high-variance features uniformly across 8 layers. The permuted data is then
    split into 8 layers, each comprising 10 features that are embedded into a 10-qubit circuit.
    In each layer, an alternating rotation sequence is applied:
      - Odd-numbered layers (1, 3, 5, 7): RX → RY → RZ
      - Even-numbered layers (2, 4, 6, 8): RY → RZ → RX
    Each rotation angle is determined by 2π times the corresponding normalized feature value.
    Following the rotations, a standard ladder entanglement is uniformly implemented across all layers using
    sequential CNOT gates connecting adjacent qubits.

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
            raise ValueError(f"For Permutation-Enhanced Standard Ladder Feature Map, n_qubits should equal features_per_layer ({features_per_layer}).")

        # Create a fixed permutation to redistribute high-variance features uniformly across layers
        # Reshape the feature vector into a (features_per_layer x n_layers) matrix, then transpose and flatten
        self.permutation_indices = np.arange(total_features).reshape((self.features_per_layer, self.n_layers)).T.flatten()

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit using the Permutation-Enhanced Standard Ladder Feature Map.
        
        The 80-dimensional normalized input is first permuted and split into 8 layers of 10 features each.
        In each layer, an alternating rotation sequence is applied:
          - For odd-numbered layers: RX → RY → RZ
          - For even-numbered layers: RY → RZ → RX
        with every rotation angle computed as 2π times the corresponding feature value.
        Finally, a standard ladder entanglement is applied using sequential CNOT gates connecting adjacent qubits.
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, got {x.shape[0]}.")
        
        # Apply the fixed permutation to redistribute features across layers
        permuted_x = x[self.permutation_indices]
        
        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = permuted_x[start_idx:end_idx]
            
            # Apply rotations for each qubit in the current layer using the alternating sequence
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
            
            # Apply standard ladder entanglement: sequential CNOT gates connecting adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
