import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Milder Progressive Scaling with Simplified Global All-to-All Entanglement Feature Map.

    In this design, an 80-dimensional input vector is divided into eight equal blocks corresponding to eight layers.
    For each block j (j = 1,...,8), the following operations are performed on a 10-qubit register:
      1. Reupload the 10-dimensional block by applying an RY rotation on each qubit. The rotation angle for a given qubit is computed as:
           angle = π * (1 + 0.01 * (j - 1)) * (input feature value)
      2. A chain entanglement is then applied via sequential CNOT gates connecting adjacent qubits (from qubit 0 to qubit 9).
    Finally, after all layers, the circuit concludes with a global all-to-all entanglement stage where CZ gates are applied between every pair of qubits.

    This feature map utilizes fixed, non-trainable parameters and linear operations, making it well-suited for QSVM implementations on current NISQ devices.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, delta: float = 0.01, scale: float = np.pi) -> None:
        """
        Initialize the Milder Progressive Scaling with Simplified Global All-to-All Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (expected to be 10 for this implementation).
            n_layers (int, optional): Number of layers for reuploading the features. Default is 8.
            delta (float, optional): Scaling factor for the progressive adjustment of rotation angles. Default is 0.01.
            scale (float, optional): Base scale factor for the rotation angles (multiplied by π). Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.delta: float = delta
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The 80-dimensional input vector x is divided into eight blocks of equal size, where each block corresponds to a layer.
        For each layer j (1-indexed):
          1. Apply an RY rotation to each qubit k with angle:
                 angle = scale * (1 + delta * (j - 1)) * x[10*(j-1) + k]
          2. Implement a chain entanglement by applying CNOT gates between adjacent qubits.
        Afterwards, a final global entanglement stage is performed by interconnecting all qubits via CZ gates between every pair (i, j) with i < j.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * n_layers,). For a 10-qubit circuit with 8 layers, x.shape should be (80,).
        """
        expected_features = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")

        # Process each reuploading layer
        for j in range(1, self.n_layers + 1):
            offset = (j - 1) * self.n_qubits
            # Apply RY rotations encoding the input features
            for qubit in range(self.n_qubits):
                feature_index = offset + qubit
                angle = self.scale * (1 + self.delta * (j - 1)) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement: sequential CNOT gates between adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Final global all-to-all entanglement using CZ gates
        # Apply CZ gate between every pair of qubits (i, j) with i < j
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
