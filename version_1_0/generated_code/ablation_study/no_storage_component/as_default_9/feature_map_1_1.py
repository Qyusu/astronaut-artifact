import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class LayeredNearestNeighborEncodingFeatureMap(BaseFeatureMap):
    """
    Layered Nearest-Neighbor Encoding Feature Map

    This feature map encodes an 80-dimensional input by dividing the input into layers corresponding to blocks on a 10-qubit system.
    In each layer, 10 features are embedded using RZ gates (with rotation angles equal to π times the normalized feature values).
    Afterwards, a cyclic nearest-neighbor entanglement structure is created via a ring of CNOT gates.
    Optionally, a fixed qubit permutation operator (via SWAP gates) is applied in each layer to enhance global entanglement.
    """
    def __init__(self, n_qubits: int = 10, apply_permutation: bool = True) -> None:
        """
        Initialize the Layered Nearest-Neighbor Encoding Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10) which should evenly divide the input dimension (80).
            apply_permutation (bool): Whether to apply a fixed qubit permutation (default True).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.apply_permutation: bool = apply_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the layered feature map.
        The input x is expected to be an 80-dimensional vector normalized to [0, 1].
        It is divided into layers, each encoding self.n_qubits features.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Verify that the input dimension is compatible with the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of the number of qubits.")
        n_layers: int = len(x) // self.n_qubits

        for layer in range(n_layers):
            # Encode features with RZ rotations
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle: float = np.pi * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
            
            # Apply cyclic nearest-neighbor entanglement using a ring of CNOT gates
            for qubit in range(self.n_qubits):
                target: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
            
            # Optionally apply a fixed permutation operator using SWAP gates
            if self.apply_permutation:
                # If the number of qubits is even, swap each qubit in the first half with its counterpart in the second half
                if self.n_qubits % 2 == 0:
                    half: int = self.n_qubits // 2
                    for i in range(half):
                        qml.SWAP(wires=[i, i + half])
                else:
                    # For odd number of qubits, use a cyclic adjacent swap as a fallback permutation
                    for i in range(self.n_qubits - 1):
                        qml.SWAP(wires=[i, i + 1])
