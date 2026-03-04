import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class LayeredBlockReuploadFeatureMap(BaseFeatureMap):
    """Layered Block Reuploading Feature Map.

    This feature map partitions an 80-dimensional input into several blocks (layers),
    each containing a number of features equal to the number of qubits. For each layer,
    each qubit undergoes an Rx and an Rz rotation with angles equal to 2π times the corresponding feature value.
    After the rotations, a ring entanglement using CZ gates is applied among the qubits.

    The circuit is designed such that, given an input x of length (n_layers * n_qubits),
    every feature directly influences the final quantum state.

    Example:
        For a 10-qubit device and an input of 80 features (8 layers), the circuit applies 8 layers
        of feature encoding and entanglement.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scale: float = 2 * np.pi) -> None:
        """Initialize the LayeredBlockReuploadFeatureMap.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks) to encode the input. Default is 8.
            scale (float): Scaling factor for the rotation angles (multiplied by feature values). Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the layered block reuploading quantum feature map.

        The 80-dimensional input is partitioned into n_layers blocks of n_qubits features each.
        In each layer, every qubit is rotated by an Rx followed by an Rz rotation where the rotation
        angle is computed as scale * feature. Afterwards, a ring of CZ entangling gates is applied.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,). For the default parameters,
                            the expected shape is (80,).

        Raises:
            ValueError: If the input dimension does not match n_layers * n_qubits.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {expected_dim} features, but got {x.shape[0]}.")

        # Loop over each layer/block
        for layer in range(self.n_layers):
            # For each qubit in the layer, apply Rx and Rz rotations based on the corresponding feature
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = self.scale * x[feature_index]
                qml.RX(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            
            # Apply CZ entangling gates in a ring pattern
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
