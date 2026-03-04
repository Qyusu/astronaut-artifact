import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class based on the Permutation-Enhanced Fourier Feature Map with R_Y Augmentation design.

    This design partitions the 80-dimensional PCA-reduced input (for example, for 10 qubits and 8 layers) into 8 sequential groups
    of features. In each layer, a layer-specific fixed permutation is applied to the group of features, effectively remapping
    their order. Subsequently, each qubit is operated on by a sequence of rotations: first R_Z, then R_X, and finally R_Y,
    with each rotation angle given by π multiplied by the corresponding (permuted) feature value. After applying these rotations,
    a circular entanglement scheme is established via ControlledPhaseShift (CPHASE) gates arranged in a ring, where each
    qubit acts as control for the next qubit (with the last qubit targeting the first).
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, entangle_angle: float = np.pi) -> None:
        """Initialize the Seed feature map with configurable hyperparameters.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers to apply. Default is 8.
            scale (float, optional): Scale factor for rotation angles. Each rotation angle is computed as scale * feature_value. Default is π.
            entangle_angle (float, optional): Fixed phase angle used in ControlledPhaseShift gates for entanglement. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        self.entangle_angle: float = entangle_angle

        # Predefine fixed permutations for each layer.
        # For demonstration, we use a cyclic permutation that shifts the feature indices by the layer index.
        self.permutations = [np.roll(np.arange(self.n_qubits), shift=l) for l in range(self.n_layers)]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation-Enhanced Fourier Feature Map with R_Y Augmentation.

        The 80-dimensional input is partitioned into n_layers groups (each of size n_qubits). For each layer, the group of features
        is rearranged using a fixed permutation specific to that layer. Then, for every qubit in the layer, three rotations are applied:
            1. R_Z rotation with angle = scale * feature_value
            2. R_X rotation with angle = scale * feature_value
            3. R_Y rotation with angle = scale * feature_value
        Finally, a circular entanglement is created using ControlledPhaseShift gates connecting each qubit to its neighbor in a ring.

        Args:
            x (np.ndarray): Input data, expected to have shape (n_layers * n_qubits,). For instance, for 10 qubits and 8 layers, x should have 80 elements.
        """
        # Verify input dimension
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer
        for layer in range(self.n_layers):
            start_index = layer * self.n_qubits
            end_index = (layer + 1) * self.n_qubits
            # Extract the current layer's features
            layer_features = x[start_index:end_index]
            
            # Apply the layer-specific fixed permutation
            permuted_features = layer_features[self.permutations[layer]]
            
            # Apply sequential rotations on each qubit using the permuted feature value
            for qubit in range(self.n_qubits):
                feature_value = permuted_features[qubit]
                # First rotation: R_Z with angle = scale * feature_value
                qml.RZ(phi=self.scale * feature_value, wires=qubit)
                # Second rotation: R_X with angle = scale * feature_value
                qml.RX(phi=self.scale * feature_value, wires=qubit)
                # Third rotation: R_Y with angle = scale * feature_value
                qml.RY(phi=self.scale * feature_value, wires=qubit)
            
            # Apply circular entanglement using ControlledPhaseShift (CPHASE) gates in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle, wires=[qubit, next_qubit])
