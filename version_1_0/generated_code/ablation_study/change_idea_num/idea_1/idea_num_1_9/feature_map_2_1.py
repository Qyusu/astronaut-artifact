import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class AlternatingRotationsMixedEntanglementFeatureMap(BaseFeatureMap):
    """Alternating Rotations with Mixed Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into eight blocks of 10 features each,
    with each block corresponding to one layer on a 10-qubit device. For odd layers (layers 1, 3, 5, 7),
    every qubit undergoes an Rx rotation followed by an Rz rotation with angles equal to 2π times the
    corresponding feature value. A ring entanglement pattern is then applied via CZ gates between adjacent
    qubits in a cyclic manner. For even layers (layers 2, 4, 6, 8), the sequence is reversed (Rz followed
    by Rx) and a star entanglement pattern is used, where a designated central qubit (wire 0) is entangled with
    all other qubits via CZ gates. This alternating scheme effectively encodes all 80 input features
    while capturing diverse feature correlations.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scale: float = 2 * np.pi) -> None:
        """Initialize the Alternating Rotations with Mixed Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers in the circuit. Default is 8 (for 80 input features).
            scale (float): Scaling factor applied to input features. Rotation angles are computed as scale * feature.
                           Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the alternating rotations with mixed entanglement feature map.

        The input vector x (expected shape: n_layers * n_qubits) is partitioned into blocks of n_qubits features.
        For odd layers (1-indexed odd, corresponding to 0-indexed even layers), each qubit is rotated with Rx then Rz
        and a ring entanglement (CZ gates between qubit i and (i+1) mod n_qubits) is applied.
        For even layers, each qubit is rotated with Rz then Rx and a star entanglement pattern is applied
        with the central qubit (wire 0) entangled with all others.

        Args:
            x (np.ndarray): Input data array with shape (n_layers * n_qubits,). For default parameters, shape should be (80,).

        Raises:
            ValueError: If the input dimension does not match n_layers * n_qubits.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {expected_dim} features, but got {x.shape[0]}.")

        # Loop over each layer
        for layer in range(self.n_layers):
            # Calculate block start index for the current layer
            start_idx = layer * self.n_qubits
            
            # For 0-indexed layers, even indices correspond to odd-numbered layers (1,3,5,7)
            if layer % 2 == 0:
                # Odd layers: Rotation order: Rx followed by Rz
                for qubit in range(self.n_qubits):
                    feature_value = x[start_idx + qubit]
                    angle = self.scale * feature_value
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                
                # Apply ring entanglement: CZ gates between adjacent qubits (cyclic)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even layers: Rotation order: Rz followed by Rx
                for qubit in range(self.n_qubits):
                    feature_value = x[start_idx + qubit]
                    angle = self.scale * feature_value
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                
                # Apply star entanglement: central qubit (wire 0) entangled with all other qubits
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
