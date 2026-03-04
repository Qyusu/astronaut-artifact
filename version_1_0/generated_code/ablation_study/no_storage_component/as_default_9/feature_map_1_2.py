import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class AllToAllEntangledLayeredFeatureMap(BaseFeatureMap):
    """
    All-to-All Entangled Layered Feature Map

    This feature map partitions an 80-dimensional input into layers corresponding to [0, 1] normalized features on a 10-qubit system.
    Each layer encodes 10 features. In each layer, every qubit is rotated using an RY gate with an angle equal to π times its corresponding feature.
    Following the rotations, an all-to-all entanglement is established by applying controlled-Z (CZ) gates between every unique pair of qubits.
    """
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the All-to-All Entangled Layered Feature Map.

        Args:
            n_qubits (int): Number of qubits (default 10). The input dimension is assumed to be a multiple of n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the All-to-All Entangled Layered Feature Map.
        The input x is expected to be an 80-dimensional vector with values normalized to [0, 1].
        It is partitioned into layers, each encoding n_qubits features.

        For each layer:
          - Each qubit undergoes an RY rotation with angle = π * (feature value).
          - An all-to-all entanglement is applied using CZ gates between every unique pair of qubits.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Ensure the input dimension is a multiple of the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of the number of qubits.")

        n_layers: int = len(x) // self.n_qubits

        for layer in range(n_layers):
            # Apply RY rotations to encode features for this layer
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Apply all-to-all entanglement using controlled-Z (CZ) gates between every unique pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
