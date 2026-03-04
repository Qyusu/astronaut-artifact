import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualRingIntraLayerEntanglementMap(BaseFeatureMap):
    """Dual-Ring Intra-Layer Entanglement Map.

    This feature map divides an 80-dimensional PCA-reduced feature vector into 4 layers, each mapped onto a 10-qubit subsystem.
    Each qubit encodes 2 features: the first is encoded via an Rz rotation (with angle = π·α·feature) and the second via an Rx rotation
    (with angle = π·α·feature). After the local encoding, a dual‐ring entanglement topology is applied:
      - A cyclic ring of CNOT gates connects each qubit to its immediate neighbor.
      - A cyclic ring of CNOT gates connects each qubit to its next-nearest neighbor.
    This promotes robust intra-layer entanglement in a resource-efficient manner.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Dual-Ring Intra-Layer Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Ring Intra-Layer Entanglement Map.
        
        The input x is a 1D NumPy array with 80 features. It is divided into 4 layers (20 features per layer).
        In each layer, for each qubit (indexed from 0 to 9), two features are used:
          - The first feature (at index base_offset + 2*j) is encoded via an Rz rotation with angle = π·α·feature.
          - The second feature (at index base_offset + 2*j + 1) is encoded via an Rx rotation with angle = π·α·feature.
        Afterwards, a dual-ring entanglement block is applied consisting of:
          1. A cyclic ring of CNOT gates connecting each qubit to its immediate neighbor.
          2. A cyclic ring of CNOT gates connecting each qubit to its next-nearest neighbor.
        These operations are performed sequentially for each of the 4 layers.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_features = 4 * 2 * self.n_qubits  # 4 layers * 2 features per qubit * n_qubits (e.g., 80 for 10 qubits)
        if len(x) != required_features:
            raise ValueError(f"Input feature vector length must be {required_features}, but got {len(x)}.")
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding for current layer
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit      # Index for first feature (Rz rotation)
                idx_rx = base_offset + 2 * qubit + 1  # Index for second feature (Rx rotation)
                angle_rz = np.pi * self.alpha * x[idx_rz]
                angle_rx = np.pi * self.alpha * x[idx_rx]
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Dual-ring intra-layer entanglement
            # First ring: nearest neighbor entanglement
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            # Second ring: next-nearest neighbor entanglement
            for i in range(self.n_qubits):
                second_neighbor = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, second_neighbor])
