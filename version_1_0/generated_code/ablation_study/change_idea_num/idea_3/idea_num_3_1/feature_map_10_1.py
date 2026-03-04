import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProjectionWithFixedScalingAndUniformCyclicEntanglementMap(BaseFeatureMap):
    """Projection with Fixed Scaling and Uniform Cyclic Entanglement Map.

    This feature map implements a fixed, non-trainable encoding of an 80-dimensional input vector x.
    First, a fixed projection matrix P (e.g., obtained via PCA) is applied to x, yielding x' = P · x, which reorients the
    feature space to expose subtle correlations. An optional fixed normalization (using offline-computed statistics)
    can be applied to x' to standardize the distribution. The resulting vector is then evenly divided into 4 layers,
    each corresponding to a 10-qubit register (with 20 features per layer, or 2 features per qubit in sequential order).
    In each layer, every qubit applies an Rz rotation (angle = π · α * first feature) followed by an Rx rotation
    (angle = π · α * second feature). Finally, a uniform cyclic entanglement block is applied, in which CNOT gates
    connect each qubit j to its immediate neighbor (with wrap-around).

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Base scaling factor for rotation angles. The applied rotation angle is π * alpha * feature.
                                   Defaults to 1.0.
        P (np.ndarray, optional): A fixed projection matrix of shape (total_features, total_features), where total_features
                                   = 4 * 2 * n_qubits (typically 80 for a 10-qubit simulator). If None, the identity matrix
                                   is used. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, P: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.total_features = 4 * 2 * self.n_qubits  # e.g., for n_qubits = 10, total_features = 80
        if P is None:
            self.P = np.eye(self.total_features)
        else:
            if P.shape != (self.total_features, self.total_features):
                raise ValueError(f"Projection matrix P must have shape ({self.total_features}, {self.total_features}), "
                                 f"but got {P.shape}")
            self.P = P

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Projection with Fixed Scaling and Uniform Cyclic Entanglement Map.
        
        The input x (a 1D numpy array of length 80) is first transformed via the projection x' = P · x.
        An optional normalization is then applied to x' using min–max scaling to ensure that the features lie within [0,1].
        The normalized vector is divided into 4 layers, each with 20 features. In each layer, every qubit encodes a pair of
        sequential features: the first feature is applied via an Rz rotation (angle = π * alpha * feature) and the second
        via an Rx rotation (angle = π * alpha * feature). Finally, a cyclic entanglement block is applied using CNOT gates
        connecting qubit j to qubit ((j + 1) mod n_qubits).
        
        Args:
            x (np.ndarray): Input feature vector of length {total_features}.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Step 1: Apply the fixed projection: x' = P · x
        x_projected = np.dot(self.P, x)
        
        # Step 2: Optional normalization using min-max scaling
        min_val = np.min(x_projected)
        max_val = np.max(x_projected)
        if np.isclose(max_val, min_val):
            x_norm = np.zeros_like(x_projected)
        else:
            x_norm = (x_projected - min_val) / (max_val - min_val)
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        # Process each of the 4 layers
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: for each qubit, encode a pair of features
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature in the pair (for Rz)
                idx_rx = base_offset + 2 * qubit + 1   # Second feature in the pair (for Rx)
                angle_rz = np.pi * self.alpha * x_norm[idx_rz]
                angle_rx = np.pi * self.alpha * x_norm[idx_rx]
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Uniform cyclic entanglement: apply CNOT gates connecting each qubit to its immediate neighbor
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_qubit])
