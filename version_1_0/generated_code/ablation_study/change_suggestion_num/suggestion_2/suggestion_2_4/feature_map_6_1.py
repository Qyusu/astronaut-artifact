import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Even-Layer Cyclic Reuploading Feature Map.

    This feature map partitions an 80-dimensional input vector into eight blocks of 10 features each, corresponding to an 8-layer
    reuploading process on a 10-qubit system. In each layer, the following operations are applied:
      1. Fixed RY rotations are applied on each qubit with the rotation angle set to π multiplied by the corresponding feature value.
      2. An entanglement operation is performed:
         - In odd-numbered layers (layers 1, 3, 5, 7), a simple chain entanglement is implemented via sequential CNOT gates connecting adjacent qubits.
         - In even-numbered layers (layers 2, 4, 6, 8), the chain entanglement is augmented by adding a cyclic connection via an extra CNOT gate
           from the last qubit (qubit 9) back to the first qubit (qubit 0).

    This alternating entanglement pattern promotes a balanced mix of local feature mixing and enhanced global connectivity,
    which is vital for robust quantum feature encoding in QSVM kernels.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8) -> None:
        """Initialize the Uniform Even-Layer Cyclic Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            n_layers (int, optional): Number of encoding layers. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Even-Layer Cyclic Reuploading Feature Map.

        The input feature vector is expected to have a length of n_qubits * n_layers (typically 80 for 10 qubits and 8 layers).
        For each layer, the following operations are performed:
          1. Each feature in the block is encoded with an RY rotation using an angle equal to π * feature_value.
          2. A chain entanglement is established via sequential CNOT gates linking qubits 0 → 1, 1 → 2, …, 8 → 9.
          3. For even-numbered layers (human counting: layers 2, 4, 6, 8), an extra cyclic connection is added
             by applying a CNOT gate from the last qubit (qubit 9) back to the first qubit (qubit 0).

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")

        for layer in range(self.n_layers):
            offset: int = layer * self.n_qubits
            # Apply RY rotations for each qubit using the corresponding feature value
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Apply chain entanglement: sequential CNOT gates connecting qubits 0 to 9
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # For even-numbered layers (human counting: 2, 4, 6, 8), add a cyclic connection from qubit 9 to qubit 0
            if (layer + 1) % 2 == 0:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
