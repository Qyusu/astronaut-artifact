import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Triple Rotation with Butterfly Global CNOT Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers, each with 10 features.
    In each layer, every qubit is rotated with a fixed sequence of three rotations (R_Z, R_X, R_Y),
    where each rotation angle is π multiplied by the corresponding feature value.
    Local entanglement is established via adjacent CNOT gates (i.e., qubit j to qubit j+1).
    For the global entanglement stage, a butterfly network is implemented:
      - Stage 1: For the first half of the qubits, a CNOT gate connects qubit i to qubit i+n/2.
      - Stage 2: Additional CNOT gates are applied for specific qubit pairs (designed for a 10-qubit system),
                  namely connecting qubits (1,4), (2,5), (6,9) and (7,10) in one-indexed notation,
                  which correspond to (0,3), (1,4), (5,8), (6,9) in zero-indexed notation.
    The PCA-reduced input must be normalized (e.g., to the range [0,1]) so that scaling by π
    yields effective and bounded rotation angles. This design is intended to enhance kernel expressiveness
    while reducing the number of global CNOT operations relative to an all-to-all entanglement scheme.
    
    Note: Although the feature map is structured in a way that is parameterized by the number of qubits,
    the butterfly global entanglement pattern (in Stage 2) is defined for a 10-qubit system.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi) -> None:
        """Initialize the Uniform Triple Rotation with Butterfly Global CNOT Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For the intended use, this should be 10.
            n_layers (int, optional): Number of layers. Default is 8 (yielding n_qubits * 8 = 80 features).
            scale (float, optional): Scale factor for rotation angles (each rotation angle = scale * feature_value). Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Triple Rotation with Butterfly Global CNOT Entanglement feature map.

        The 80-dimensional input x is partitioned into n_layers groups (each of size n_qubits).
        For each layer:
          1. Each qubit is rotated with R_Z, then R_X, then R_Y using an angle equal to scale * feature_value.
          2. Local entanglement is applied by connecting adjacent qubits via CNOT gates.
        After processing all layers, a butterfly global entanglement network is applied in two stages:
          - Stage 1: For i in the first half of the qubits, a CNOT is applied between qubit i and qubit i + n_qubits/2.
          - Stage 2: For a set of fixed qubit pairs (defined for a 10-qubit system), additional CNOTs are applied.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,). For a 10-qubit system and 8 layers, x must have 80 features.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            layer_end = layer_start + self.n_qubits
            # For each qubit in the layer, apply the rotation sequence
            for qubit in range(self.n_qubits):
                feature_value = x[layer_start + qubit]
                angle = self.scale * feature_value
                # Apply rotations in the order: R_Z, then R_X, then R_Y (i.e., R_Z first, followed by R_X, then R_Y)
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            
            # Apply local entanglement: adjacent qubits connected by CNOT gates
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage: Butterfly network
        # Stage 1: Connect the first half of qubits with the corresponding qubits in the second half
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])

        # Stage 2: Apply additional butterfly CNOTs if the system is a 10-qubit system
        if self.n_qubits == 10:
            # Mapping from one-indexed pairs {(1,4), (2,5), (6,9), (7,10)}
            # to zero-indexed pairs: (0,3), (1,4), (5,8), (6,9)
            butterfly_pairs = [(0, 3), (1, 4), (5, 8), (6, 9)]
            for (p, q) in butterfly_pairs:
                qml.CNOT(wires=[p, q])
