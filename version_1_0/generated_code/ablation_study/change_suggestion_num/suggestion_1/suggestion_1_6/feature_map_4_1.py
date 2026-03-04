import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Alternating Global CNOT Triple Rotation feature map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential layers, each with 10 features.
    For each layer, the qubits are rotated using a triple rotation sequence with alternating orders:
      - For odd layers (1st, 3rd, etc.): rotations are applied in the order R_Z, R_X, and then R_Y.
      - For even layers (2nd, 4th, etc.): rotations are applied in the reverse order: R_Y, R_X, and then R_Z.
    The rotation angle for each gate is computed as π multiplied by the corresponding feature value.

    After the rotations in each layer, local entanglement is achieved via adjacent CNOT gates between neighboring qubits
    (i.e., CNOT on qubits 0-1, 1-2, ..., 8-9).
    Finally, a global entanglement stage is applied by using an all-to-all network of CNOT gates across all qubits.
    This dual-level entanglement strategy, combined with the alternating rotation orders, is intended to break symmetry and
    mitigate saturation effects, thereby improving kernel expressiveness for QSVM classification.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi) -> None:
        """Initialize the Alternating Global CNOT Triple Rotation feature map.

        Args:
            n_qubits (int): Number of qubits. For execution on a 10-qubit simulator, this should be 10.
            n_layers (int, optional): Number of layers. Default is 8 (yielding 8*10=80 features).
            scale (float, optional): Scale factor for rotation angles (angle = scale * feature_value).
                                      Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Global CNOT Triple Rotation feature map.

        The 80-dimensional input x is divided into n_layers groups (each of size n_qubits). For each layer:
          - The corresponding 10 features are encoded on the qubits via a triple rotation sequence.
            If the layer is odd (1st, 3rd, etc.), the rotation order is: R_Z, R_X, R_Y.
            If the layer is even (2nd, 4th, etc.), the rotation order is reversed: R_Y, R_X, R_Z.
            Each rotation angle is computed as (scale * feature_value), with scale typically set as π.
          - A local entanglement is introduced by applying CNOT gates between adjacent qubits (0→1, 1→2, ..., 8→9).
        After all layers, a global entanglement unitary is applied by connecting every pair of qubits with CNOT gates.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,). For a 10-qubit device and 8 layers, x must have 80 features.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            # Extract the relevant features for the current layer
            layer_features = x[start_idx:end_idx]

            # Determine rotation order based on the layer index (1-indexed for odd/even checking)
            # Odd layers (1st, 3rd, ...) use: R_Z -> R_X -> R_Y
            # Even layers (2nd, 4th, ...) use: R_Y -> R_X -> R_Z
            is_odd_layer = ((layer + 1) % 2) == 1

            # Apply triple rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                angle = self.scale * layer_features[qubit]
                if is_odd_layer:
                    # Odd layer: apply rotations in order R_Z, then R_X, then R_Y
                    qml.RZ(phi=angle, wires=qubit)
                    qml.RX(phi=angle, wires=qubit)
                    qml.RY(phi=angle, wires=qubit)
                else:
                    # Even layer: apply rotations in reverse order: R_Y, then R_X, then R_Z
                    qml.RY(phi=angle, wires=qubit)
                    qml.RX(phi=angle, wires=qubit)
                    qml.RZ(phi=angle, wires=qubit)

            # Apply local entanglement within the layer using adjacent CNOT gates
            for control in range(self.n_qubits - 1):
                target = control + 1
                qml.CNOT(wires=[control, target])

        # Apply final global entanglement: an all-to-all network of CNOT gates
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CNOT(wires=[i, j])
