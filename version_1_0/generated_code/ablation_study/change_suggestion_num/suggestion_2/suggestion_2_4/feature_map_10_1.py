import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Milder Progressive Scaling with Direct Star Entanglement Feature Map.

    In this design, an 80-dimensional input is split into eight equal blocks corresponding to eight layers on a 10-qubit circuit.
    In the j-th layer (j = 1,...,8), each qubit is rotated using an RY gate with an angle given by:
        angle = π * (1 + 0.01 * (j - 1)) * (input_feature)
    After the rotations in each layer, a chain entanglement is applied using sequential CNOT gates connecting adjacent qubits.
    Finally, a direct star entanglement is implemented by connecting the hub qubit (wire 1) via CZ gates to all other qubits.
    This combination of local chain entanglement and a final star configuration captures both local and global correlations,
    and is tailored for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, delta: float = 0.01, scale: float = np.pi) -> None:
        """
        Initialize the Milder Progressive Scaling with Direct Star Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (expected to be 10 for this implementation).
            n_layers (int, optional): Number of layers for feature reuploading. Default is 8.
            delta (float, optional): Scaling factor for the progressive rotation angles. Default is 0.01.
            scale (float, optional): Base scaling factor (multiplied by π) for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.delta: float = delta
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The 80-dimensional input vector x is divided into eight blocks, each corresponding to a layer.
        For each layer j (1-indexed):
          1. Each qubit k receives an RY rotation with an angle:
                 angle = scale * (1 + delta * (j - 1)) * x[10*(j-1) + k]
          2. A chain entanglement is applied with CNOT gates connecting qubits sequentially from 0 to n_qubits-1.
        After all layers have been processed, a final star entanglement is applied by connecting the hub qubit (wire 1)
        to all other qubits via CZ gates.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * n_layers,). For a 10-qubit circuit with 8 layers, x.shape should be (80,).
        """
        expected_features = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")

        # Process each layer
        for j in range(1, self.n_layers + 1):
            offset = (j - 1) * self.n_qubits
            # Apply RY rotations to each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = offset + qubit
                angle = self.scale * (1 + self.delta * (j - 1)) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement: CNOT gates connecting qubits sequentially
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Final global entanglement with a star configuration
        # Using qubit 1 as the hub, connect it via CZ gates to every other qubit
        for i in range(self.n_qubits):
            if i != 1:
                qml.CZ(wires=[1, i])
