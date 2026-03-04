import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Progressive Scaling with Mid-Circuit Star and Final Star Entanglement Feature Map.

    In this design, the 80-dimensional PCA-reduced input is divided into 8 blocks of 10 features.
    For layers j = 1 to 8 (implemented here as 0-indexed layers 0 to 7):
      - Each layer encodes its block of 10 features via RY rotations on each qubit.
        The rotation angle for the j-th layer is given by:
            angle = π * (1 + δ * (j)) * feature_value
        (with j = 0 corresponding to the 1st layer in one-indexed notation).
      - Immediately after the rotations in each layer, a chain entanglement is applied using
        forward CNOT gates between adjacent qubits.
    After the first four layers, a mid-circuit star entanglement is applied by entangling the star center
    (qubit 0) with all other qubits via CZ gates. After processing layers 5 to 8, a final star entanglement
    (again connecting qubit 0 to all other qubits) is applied to foster long-range correlations.

    The hyperparameter δ (delta) controls the progressive scaling of the rotations across layers.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, delta: float = 0.1, scale: float = np.pi) -> None:
        """Initialize the Progressive Scaling with Mid-Circuit Star and Final Star Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (e.g., 10).
            n_layers (int, optional): Number of layers (blocks) to sequentially embed the input. Default is 8.
            delta (float, optional): Progressive scaling parameter for the rotation angles. Default is 0.1.
            scale (float, optional): Base scaling factor for the rotations (multiplied by π). Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.delta: float = delta
        self.scale: float = scale  # Base scaling factor (π)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Progressive Scaling with Mid-Circuit Star and Final Star Entanglement Feature Map.

        The input x is an 80-dimensional vector (n_layers * n_qubits) that is partitioned into 8 layers.
        For each layer:
          1. Each qubit is rotated about the Y-axis using an RY gate with an angle:
                angle = scale * (1 + delta * (j)) * x_feature
             where j is the layer index (0-indexed) and x_feature is the corresponding feature.
          2. A chain entanglement is applied via forward CNOT gates between adjacent qubits.
        After the first 4 layers, a mid-circuit star entanglement is applied using CZ gates that connect the
        star center (qubit 0) to all other qubits. Similarly, after the remaining 4 layers, a final star entanglement
        is applied.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * n_layers,).
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match the expected {expected_features}.")

        # Process the first 4 layers (layers 0 to 3)
        for j in range(0, 4):
            offset: int = j * self.n_qubits
            # Apply RY rotations to encode the j-th block of features
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                # Progressive scaling factor: layer j corresponds to (1 + delta * j)
                angle: float = self.scale * (1 + self.delta * j) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement: CNOT between adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply mid-circuit star entanglement: connect qubit 0 to all other qubits via CZ gates
        for i in range(1, self.n_qubits):
            qml.CZ(wires=[0, i])

        # Process the remaining 4 layers (layers 4 to 7)
        for j in range(4, self.n_layers):
            offset = j * self.n_qubits
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                angle: float = self.scale * (1 + self.delta * j) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement: CNOT between adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply final star entanglement: connect qubit 0 to all other qubits via CZ gates
        for i in range(1, self.n_qubits):
            qml.CZ(wires=[0, i])
