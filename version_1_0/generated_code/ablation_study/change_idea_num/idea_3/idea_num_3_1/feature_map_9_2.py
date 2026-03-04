import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProjectionWithUniformDualRingEntanglementMap(BaseFeatureMap):
    """Projection with Uniform Dual-Ring Entanglement Map.

    This feature map begins by applying a fixed, non-trainable linear projection matrix P to the 80-dimensional
    input vector x, yielding a transformed vector x' = P · x. A normalization (min-max scaling) is then applied
    to the projected vector to ensure uniform feature scaling. The normalized vector is evenly divided into 4 layers,
    each corresponding to a 10-qubit subsystem (i.e. 20 features per layer, with each qubit receiving 2 sequential
    features). For each qubit, an Rz rotation is applied using the first feature (angle = π·alpha·feature) followed
    by an Rx rotation using the second feature (angle = π·alpha·feature). To enhance intra-layer mixing, a
    dual-ring entanglement topology is used: the first ring connects each qubit to its immediate neighbor (using
    modulo arithmetic), and the second ring connects each qubit to its next-nearest neighbor. The scaling factor
    π·alpha is determined offline to ensure robust performance.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the rotation angles. Each rotation angle is computed as π * alpha * feature.
                                   Defaults to 1.0.
        P (np.ndarray, optional): A fixed projection matrix of shape (total_features, total_features), where
                                   total_features = 4 * 2 * n_qubits (typically 80 for 10 qubits). If None, the identity
                                   matrix is used. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, P: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.total_features = 4 * 2 * self.n_qubits  # 4 layers * 2 features per qubit
        if P is None:
            self.P = np.eye(self.total_features)
        else:
            if P.shape != (self.total_features, self.total_features):
                raise ValueError(f"Projection matrix P must have shape ({self.total_features}, {self.total_features}), but got {P.shape}")
            self.P = P

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Projection with Uniform Dual-Ring Entanglement Map.
        
        The input x is a 1D numpy array of length 80. First, the projection is applied: x' = P · x. Then a min-max
        normalization is performed on x' to scale the features to the [0, 1] range. The normalized vector is divided into
        4 layers (each with 20 features). In each layer, the 10-qubit register encodes sequential pairs of features:
          - An Rz rotation is applied using the first feature of the pair (angle = π * alpha * feature),
          - Followed by an Rx rotation using the second feature (angle = π * alpha * feature).
        After local encoding, a dual-ring entanglement block is applied:
          1. A cyclic ring of CNOT gates connects each qubit to its immediate neighbor.
          2. A second cyclic ring connects each qubit to its next-nearest neighbor.
        
        Args:
            x (np.ndarray): Input feature vector of length 80.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")

        # Apply the fixed projection: x' = P · x
        x_projected = np.dot(self.P, x)

        # Min-max normalization on x_projected to scale features to [0, 1]
        min_val = np.min(x_projected)
        max_val = np.max(x_projected)
        if np.isclose(max_val, min_val):
            x_norm = np.zeros_like(x_projected)
        else:
            x_norm = (x_projected - min_val) / (max_val - min_val)

        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer

        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: for each qubit, encode a pair of features
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit      # First feature (for Rz)
                idx_rx = base_offset + 2 * qubit + 1  # Second feature (for Rx)
                angle_rz = np.pi * self.alpha * x_norm[idx_rz]
                angle_rx = np.pi * self.alpha * x_norm[idx_rx]
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Dual-ring entanglement:
            # First ring: connect each qubit to its immediate neighbor (cyclically)
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            # Second ring: connect each qubit to its next-nearest neighbor (cyclically)
            for i in range(self.n_qubits):
                next2 = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, next2])
