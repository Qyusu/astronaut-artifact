import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Calibrated Progressive Scaling with Final Star Global Entanglement Feature Map.

    This feature map segments an 80-dimensional input into eight blocks, sequentially reuploading them into a 10-qubit quantum circuit.
    In the j-th layer (j = 1,...,8), each qubit is rotated via an RY gate by an angle computed as:
        angle = π × (1 + δ × (j - 1)) × input_feature
    where δ (default 0.03) gently scales the rotation angle across layers. After each layer, chain entanglement is established
    using successive CNOT gates among adjacent qubits. After all layers have been applied, a fixed RZ rotation with phase β (default 0.05π)
    is applied to a designated hub qubit, followed by a star-structured global entanglement via CZ gates connecting the hub qubit
    to all other qubits. This architecture is designed to consolidate local and global features for QSVM classification.
    
    Note: Although the design is generic, it will be executed on a 10-qubit simulator (implying an input size of 80 features).
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, delta: float = 0.03, beta: float = 0.05 * np.pi, scale: float = np.pi) -> None:
        """Initialize the Calibrated Progressive Scaling with Final Star Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (typically 10 for this implementation).
            n_layers (int, optional): Number of layers for reuploading features. Default is 8.
            delta (float, optional): Scaling factor for progressive rotation angles. Default is 0.03.
            beta (float, optional): Fixed phase parameter for calibrating the hub qubit (in radians). Default is 0.05π.
            scale (float, optional): Base scale factor for rotation angles (multiplied by π). Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.delta: float = delta
        self.beta: float = beta
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input x is partitioned into eight blocks (each of size 'n_qubits'). For each layer j (1-indexed):
          1. Each qubit k is rotated using an RY gate with
                 angle = scale * (1 + delta * (j - 1)) * x[index]
             where index = (j - 1) * n_qubits + k.
          2. A chain entanglement is applied via consecutive CNOT gates among adjacent qubits.
        After processing all layers, a calibration RZ rotation is applied to the hub qubit (qubit 0), and then a star entanglement
        is realized by applying CZ gates between the hub and all other qubits.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * n_layers,).
        """
        expected_features = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")

        # Process each reuploading layer (j = 1, 2, ..., n_layers)
        for j in range(1, self.n_layers + 1):
            offset = (j - 1) * self.n_qubits
            # Apply RY rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index = offset + qubit
                angle = self.scale * (1 + self.delta * (j - 1)) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement using successive CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Final calibration and star global entanglement
        # Calibrate the hub qubit (chosen as qubit 0) with an RZ rotation
        qml.RZ(phi=self.beta, wires=[0])
        
        # Apply star entanglement: hub qubit (qubit 0) entangles with all other qubits using CZ gates
        for i in range(1, self.n_qubits):
            qml.CZ(wires=[0, i])
