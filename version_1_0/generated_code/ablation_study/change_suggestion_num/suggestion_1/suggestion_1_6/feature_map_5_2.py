import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Triple Rotation with Ring Global CPHASE Network Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers, each with 10 features.
    In every layer, each qubit undergoes a fixed sequence of three rotations: R_Z, then R_X, then R_Y,
    with each rotation angle equal to π multiplied by the corresponding feature value. 
    Local entanglement within each layer is implemented using adjacent Controlled-Phase (CPHASE) gates
    between qubits j and j+1. After processing all layers, a global entanglement is applied using a ring
    network structure, where each qubit is connected to its neighbor in a cyclic manner, i.e., qubit j to
    qubit (j+1) modulo the total number of qubits (forming a closed loop).

    The PCA-reduced input must be normalized (e.g., to the range [0,1]) so that scaling by π results
    in effective, bounded rotation angles for non-trainable encoding.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, phase: float = np.pi) -> None:
        """Initialize the Uniform Triple Rotation with Ring Global CPHASE Network feature map.

        Args:
            n_qubits (int): Number of qubits. For the intended design, typically n_qubits=10.
            n_layers (int, optional): Number of layers. Default is 8 (resulting in 80 features total).
            scale (float, optional): Scale factor for rotation angles (each angle = scale * feature).
                                      Default is π.
            phase (float, optional): Phase angle for all CPHASE gates. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        self.phase: float = phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Triple Rotation with Ring Global CPHASE Network.

        The 80-dimensional input x is partitioned into n_layers groups, each of size n_qubits.
        In each layer:
          1. Each qubit is rotated with a sequence of three rotations: first R_Z, then R_X, then R_Y.
             The rotation angle for each gate is given by scale * feature_value, with scale typically π.
          2. Local entanglement is applied via adjacent CPHASE gates (ControlledPhaseShift) between qubits j and j+1.
        After processing all layers, a global entanglement is performed using a ring network of CPHASE gates
        that connect qubits in a cyclic order.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,). For a 10-qubit system and 8 layers, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            # Apply rotations and local entanglement within the layer
            for qubit in range(self.n_qubits):
                feature_value = x[layer_start + qubit]
                angle = self.scale * feature_value
                # Apply the rotation sequence in the order: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)

            # Apply local entanglement: adjacent qubits are entangled using ControlledPhaseShift gates
            for qubit in range(self.n_qubits - 1):
                qml.ControlledPhaseShift(phi=self.phase, wires=[qubit, qubit + 1])

        # Global entanglement stage: Ring network entanglement
        # Connect each qubit with its neighbor in a cyclic fashion (last qubit connects back to the first)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.phase, wires=[qubit, next_qubit])
