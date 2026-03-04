import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DoubleLadderAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """Double Ladder Alternating Reuploading Feature Map.

    This feature map refines previous designs by introducing dual-stage ladder entanglement within each layer.
    The 80-dimensional, PCA-reduced input is partitioned into 8 layers of 10 features each. For every layer, two ladder
    entanglement stages (implemented as sequential CNOT operations connecting adjacent qubits) bracket a rotation stage.
    The rotation stage applies single-qubit rotations in a layer-dependent order. For odd-numbered layers (1-indexed),
    the rotation sequence is RX → RY → RZ, while for even-numbered layers the sequence is RY → RZ → RX. The rotation
    angles are given by multiplying the normalized input features by 2π. This dual-ladder design reinforces local correlations and
    enhances state mixing, albeit with an increased circuit depth.

    Args:
        n_qubits (int): Number of qubits. The design is independent of this but is executed on a 10-qubit simulator by default.
        n_layers (int, optional): Number of layers. Default is 8.
        features_per_layer (int, optional): Number of features per layer. Default is 10 (total input features = 80).
        angle_factor (float, optional): Scaling factor for the rotation angles. Default is 2π.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, features_per_layer: int = 10, angle_factor: float = 2 * np.pi) -> None:
        """Initialize the Double Ladder Alternating Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers. Default is 8.
            features_per_layer (int, optional): Number of features per layer. Default is 10.
            angle_factor (float, optional): Scaling factor for the rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = features_per_layer
        self.angle_factor: float = angle_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Double Ladder Alternating Reuploading Feature Map.

        The input data, x, is expected to have a shape of (n_layers * features_per_layer,), i.e. (80,).
        For each of the 8 layers in the circuit:
          1. An initial ladder entanglement (U_{E1}) is applied using sequential CNOT gates between adjacent qubits.
          2. A rotation block (U_R) is applied to each qubit. For odd layers (1-indexed), the rotations are in the order
             RX → RY → RZ. For even layers, they are applied in the order RY → RZ → RX. In both cases, the rotation
             angle is calculated as angle_factor * feature_value, where angle_factor is 2π by default.
          3. A second ladder entanglement (U_{E2}) is applied, again using sequential CNOT gates.

        Args:
            x (np.ndarray): Input data array with shape (n_layers * features_per_layer,).
        """
        if x.shape[0] != self.n_layers * self.features_per_layer:
            raise ValueError(f"Input data must have {self.n_layers * self.features_per_layer} features, but got {x.shape[0]}.")

        # Iterate over each layer
        for layer in range(self.n_layers):
            # First ladder entanglement: apply CNOTs between adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

            # Extract the features corresponding to the current layer
            start_idx = layer * self.features_per_layer
            end_idx = (layer + 1) * self.features_per_layer
            layer_features = x[start_idx:end_idx]

            # Apply rotations on each qubit based on layer parity (1-indexed):
            # Odd layers: RX -> RY -> RZ; Even layers: RY -> RZ -> RX
            for qubit in range(self.n_qubits):
                angle = self.angle_factor * layer_features[qubit]
                if (layer + 1) % 2 == 1:  # Odd layer
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # Even layer
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Second ladder entanglement: apply a second round of CNOT gates between adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
