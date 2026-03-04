import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProjectionWithFixedScalingAndUniformDualRingEntanglementMap(BaseFeatureMap):
    """Projection with Fixed Scaling and Uniform Dual-Ring Entanglement Map.

    This feature map implements a fixed, non-trainable encoding of an 80-dimensional input vector x.
    It begins by applying a fixed projection matrix P (e.g., obtained via PCA) to x to yield a transformed
    vector x' = P · x. An optional fixed normalization (using offline-computed statistics) can be applied to
    x before projection to standardize the feature distribution. The resulting vector is then uniformly divided
    into 4 layers, each corresponding to a 10-qubit register (i.e. 20 features per layer, with each qubit
    receiving 2 sequential features).

    In each layer, every qubit encodes its assigned pair of features by first applying an Rz rotation with an
    angle equal to π·α times the first feature, followed by an Rx rotation with an angle equal to π·α times
    the second feature. Here, α is a fixed scaling factor determined offline via statistical analysis to ensure
    that the rotation angles remain within optimal operational ranges. Finally, to promote robust intra-layer
    mixing, a uniform dual-ring entanglement topology is applied. The first ring connects each qubit to its
    immediate neighbor, and the second ring connects each qubit to its next-nearest neighbor, both implemented
    via CNOT gates.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Base scaling factor for rotation angles; each rotation angle is computed as π * alpha * feature.
                                   Defaults to 1.0.
        P (np.ndarray, optional): A fixed projection matrix of shape (total_features, total_features), where
                                   total_features = 4 * 2 * n_qubits (typically 80 for a 10-qubit simulator).
                                   If None, the identity matrix is used. Defaults to None.
        normalize (bool, optional): If True, perform min–max normalization on the input vector before projection.
                                    Defaults to True.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, P: np.ndarray = None, normalize: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.normalize = normalize
        self.total_features = 4 * 2 * self.n_qubits  # For 10 qubits: 4 * 2 * 10 = 80 features
        if P is None:
            self.P = np.eye(self.total_features)
        else:
            if P.shape != (self.total_features, self.total_features):
                raise ValueError(f"Projection matrix P must have shape ({self.total_features}, {self.total_features}), but got {P.shape}")
            self.P = P

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Projection with Fixed Scaling and Uniform Dual-Ring Entanglement Map.
        
        The input x is a 1D numpy array with length equal to total_features (typically 80).
        Optionally, x is first normalized via min–max scaling if self.normalize is True. Then, the fixed projection
        x' = P·x is applied. The resulting vector is divided evenly into 4 layers, each containing 20 features.
        In each layer, for each qubit, sequential pairs of features are encoded: the first feature controls an Rz rotation
        and the second controls an Rx rotation, with rotation angles computed as π * alpha * feature_value.
        Finally, a dual-ring entanglement block is applied within each layer: one cyclic ring connects each qubit to its
        immediate neighbor and a second cyclic ring connects each qubit to its next-nearest neighbor (using modulo arithmetic).
        
        Args:
            x (np.ndarray): Input feature vector of length {total_features}.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Optionally normalize the input x using min–max scaling
        if self.normalize:
            min_val = np.min(x)
            max_val = np.max(x)
            if np.isclose(max_val, min_val):
                x_norm = np.zeros_like(x)
            else:
                x_norm = (x - min_val) / (max_val - min_val)
        else:
            x_norm = x
        
        # Apply the fixed projection: x' = P · x_norm
        x_projected = np.dot(self.P, x_norm)
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: for each qubit in the layer
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature of the pair (for Rz rotation)
                idx_rx = base_offset + 2 * qubit + 1   # Second feature of the pair (for Rx rotation)
                angle_rz = np.pi * self.alpha * x_projected[idx_rz]
                angle_rx = np.pi * self.alpha * x_projected[idx_rx]
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Dual-ring entanglement block for the current layer
            # First ring: cyclic entanglement connecting each qubit to its immediate neighbor
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_qubit])
            # Second ring: cyclic entanglement connecting each qubit to its next-nearest neighbor
            for j in range(self.n_qubits):
                next2 = (j + 2) % self.n_qubits
                qml.CNOT(wires=[j, next2])
