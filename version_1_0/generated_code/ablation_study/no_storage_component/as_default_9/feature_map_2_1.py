import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualRotationLayeredAllToAllFeatureMapWithGlobalCZBlock(BaseFeatureMap):
    """
    Dual-Rotation Layered All-to-All Feature Map with Global CZ Block

    This feature map partitions 80-dimensional PCA-reduced MNIST data into layers corresponding to rounds of encoding on a 10-qubit system. 
    Each layer encodes 10 features: for each qubit, an RY rotation is applied with angle π*x followed immediately by an RZ rotation with angle π*x (x being the normalized feature). 
    An intra-layer all-to-all entanglement block is then implemented using controlled-Z (CZ) gates between every unique pair of qubits.
    After all layers are applied sequentially, a final global all-to-all CZ block is executed across the qubits to further mix inter-layer information.
    """
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Dual-Rotation Layered All-to-All Feature Map with Global CZ Block.

        Args:
            n_qubits (int): Number of qubits. Default is 10. The input dimension is assumed to be a multiple of n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The input x is expected to be an 80-dimensional vector with values normalized to [0, 1].
        It is partitioned into layers, each containing n_qubits features. For each layer:
          - Each qubit undergoes an RY rotation with angle = π * (feature) followed by an RZ rotation with the same angle.
          - An intra-layer all-to-all entanglement is established using CZ gates between every unique pair of qubits.
        After processing all layers, a final global CZ block is applied.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Ensure that the input dimension is a multiple of the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length must be a multiple of the number of qubits ({self.n_qubits}).")
        n_layers: int = len(x) // self.n_qubits

        # Process each layer
        for layer in range(n_layers):
            # Apply dual rotations (RY followed by RZ) for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            
            # Intra-layer all-to-all entanglement using controlled-Z gates
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # Global all-to-all entanglement block applied across the qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
