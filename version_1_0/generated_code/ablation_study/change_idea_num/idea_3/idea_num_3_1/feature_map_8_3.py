import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OrthogonalPreTransformedMapWithVariedCyclicEntanglement(BaseFeatureMap):
    """Orthogonal Pre-Transformed Map with Varied Cyclic Entanglement.

    This feature map first applies a fixed projection (or transformation) matrix P to the 80-dimensional input vector x,
    yielding a transformed vector x' = P·x. The transformed vector is then evenly divided into 4 layers, each corresponding
    to a 10-qubit subsystem (20 features per layer, where each qubit encodes 2 features in sequential order).
    For each qubit in a layer, an Rz rotation is applied with an angle equal to π·α times its first assigned feature
    (from x'), followed by an Rx rotation with an angle equal to π·α times its second assigned feature.
    To enhance intra-layer mixing, a layer-specific entanglement topology is applied. In particular, each layer l
    (with l = 0, 1, 2, 3 corresponding to layers 1–4) employs a distinct cyclic entanglement pattern:
      • Layer 1 (l = 0): Standard cyclic topology, where each qubit is connected to its immediate neighbor (mod n_qubits).
      • Layer 2 (l = 1): Reverse cyclic topology, connecting each qubit to its preceding neighbor.
      • Layer 3 (l = 2): Skip-based topology, where each qubit is connected to the qubit two positions ahead.
      • Layer 4 (l = 3): Linear chain without wrap-around, connecting qubit j to qubit j+1 for j = 0,..., n_qubits-2.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for rotation angles. Each rotation angle is computed as π · alpha · feature_value.
                                   Defaults to 1.0.
        P (np.ndarray, optional): A fixed projection matrix of shape (total_features, total_features), where
                                   total_features = 4 * 2 * n_qubits (typically 80). If None, the identity matrix is used.
                                   Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, P: np.ndarray = None) -> None:
        """Initialize the Orthogonal Pre-Transformed Map with Varied Cyclic Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            P (np.ndarray, optional): Projection matrix of shape (total_features, total_features) to transform the input.
                                       Defaults to None (uses identity matrix).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.total_features = 4 * 2 * self.n_qubits  # 4 layers * 2 features per qubit; e.g., 80 for 10 qubits
        if P is None:
            self.P = np.eye(self.total_features)
        else:
            if P.shape != (self.total_features, self.total_features):
                raise ValueError(f"Projection matrix P must be of shape ({self.total_features}, {self.total_features}), but got {P.shape}")
            self.P = P

    def _apply_entanglement(self, layer: int) -> None:
        """Apply a layer-specific cyclic entanglement topology on the qubits.

        The entanglement topology varies by layer:
          - Layer 0 (standard cyclic): For each qubit j, apply CNOT from q_j to q_{(j+1) mod n_qubits}.
          - Layer 1 (reverse cyclic): For each qubit j, apply CNOT from q_j to q_{(j-1) mod n_qubits}.
          - Layer 2 (skip-based): For each qubit j, apply CNOT from q_j to q_{(j+2) mod n_qubits}.
          - Layer 3 (linear chain without wrap-around): For j = 0 to n_qubits-2, apply CNOT from q_j to q_{j+1}.
        """
        if layer == 0:
            # Standard cyclic topology
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
        elif layer == 1:
            # Reverse cyclic topology
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
        elif layer == 2:
            # Skip-based topology: connect each qubit to the qubit two positions ahead
            for j in range(self.n_qubits):
                target = (j + 2) % self.n_qubits
                qml.CNOT(wires=[j, target])
        elif layer == 3:
            # Linear chain without wrap-around
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
        else:
            # Default to standard cyclic if an unexpected layer is provided
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input x is a 1D numpy array of length 80. It is first transformed via the projection x' = P·x.
        The transformed vector is then divided into 4 layers, each with 20 features (2 per qubit in a 10-qubit register).
        In each layer, for each qubit j (0 ≤ j < n_qubits), the first feature of the pair is encoded using an Rz rotation
        (angle = π·alpha·x' value) and the second feature is encoded using an Rx rotation (angle = π·alpha·x' value).
        Finally, a layer-specific entanglement block is applied using a distinct cyclic pattern.
        
        Args:
            x (np.ndarray): Input feature vector of length 80.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Apply the fixed projection: x' = P · x
        x_transformed = np.dot(self.P, x)
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        for layer in range(num_layers):
            base_idx = layer * features_per_layer
            # Local encoding for each qubit in the current layer
            for j in range(self.n_qubits):
                idx_rz = base_idx + 2 * j       # First feature of the pair
                idx_rx = base_idx + 2 * j + 1   # Second feature of the pair
                angle_rz = np.pi * self.alpha * x_transformed[idx_rz]
                angle_rx = np.pi * self.alpha * x_transformed[idx_rx]
                qml.RZ(phi=angle_rz, wires=j)
                qml.RX(phi=angle_rx, wires=j)
            
            # Apply the layer-specific cyclic entanglement topology
            self._apply_entanglement(layer)
