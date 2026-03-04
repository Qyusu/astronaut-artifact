import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map based on the Global Enhanced Triple Rotation with All-to-All CNOT design.

    This design splits an 80-dimensional normalized input into 8 sequential layers (assuming 10 features per layer),
    where each layer applies three fixed rotations in the order R_Z, R_X, and R_Y on each qubit. Each rotation angle is
    computed as π times the corresponding input feature value. After the rotations in a layer, a local entanglement stage
    is applied using a chain of adjacent CNOT gates. After processing all layers, a final global entanglement layer
    is applied using an all-to-all network of CNOT gates that connects every pair of qubits, thereby enhancing inter-layer
    correlations.
    
    The constructed circuit encodes classical data into a quantum state in a strictly linear, non-trainable manner.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi) -> None:
        """Initialize the Seed feature map with hyperparameters.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers. Default is 8.
            scale (float, optional): Scale factor for rotation angles (each angle = scale * feature_value). Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Global Enhanced Triple Rotation with All-to-All CNOT feature map.

        The 80-dimensional input x is partitioned into n_layers groups, each of length n_qubits. In each layer, for every qubit,
        three sequential rotations are applied in the order R_Z, then R_X, and finally R_Y, with each rotation angle computed as
        (scale * feature_value), where scale is typically π. Following these single-qubit operations in the layer, a local
        entanglement is performed via a chain of adjacent CNOT gates (from qubit j to j+1 for j=0,...,n_qubits-2).
        After all layers have been processed, a final global entanglement layer is applied using an all-to-all network of
        CNOT gates connecting each pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,). For a 10-qubit device and 8 layers, x should have 80 features.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            # Extract features for the current layer
            layer_features = x[start_idx:end_idx]

            # Apply triple rotations on each qubit using the corresponding feature value
            for qubit in range(self.n_qubits):
                angle = self.scale * layer_features[qubit]
                # First rotation: R_Z
                qml.RZ(phi=angle, wires=qubit)
                # Second rotation: R_X
                qml.RX(phi=angle, wires=qubit)
                # Third rotation: R_Y
                qml.RY(phi=angle, wires=qubit)

            # Apply local entanglement using a chain of adjacent CNOT gates
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # After processing all layers, apply global entanglement with an all-to-all network of CNOT gates
        for control in range(self.n_qubits - 1):
            for target in range(control + 1, self.n_qubits):
                qml.CNOT(wires=[control, target])
