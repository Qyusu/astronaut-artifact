import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProjectionWithUniformCyclicEntanglementMap(BaseFeatureMap):
    """Projection with Uniform Cyclic Entanglement Map.

    This feature map applies a fixed projection matrix P to an 80-dimensional input vector x, yielding a transformed vector x' = P · x.
    The transformed vector is then evenly divided into 4 layers, each mapped onto a 10-qubit subsystem (20 features per layer,
    or 2 features per qubit in sequential order). In each layer, every qubit applies an Rz rotation using the first feature (scaled
    by π·α) followed by an Rx rotation using the second feature (scaled by π·α). Following the local encoding, a fixed cyclic
    entanglement block is applied, where CNOT gates connect qubit j to qubit (j+1 mod 10) uniformly across all layers.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for rotation angles. Each rotation angle is computed as π * alpha * feature_value.
                                   Defaults to 1.0.
        P (np.ndarray, optional): A fixed projection matrix of shape (total_features, total_features), where
                                   total_features = 4 * 2 * n_qubits (typically 80 for 10 qubits). If None, the identity matrix is used.
                                   Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, P: np.ndarray = None) -> None:
        """Initialize the Projection with Uniform Cyclic Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
            P (np.ndarray, optional): Projection matrix of shape (total_features, total_features).
                                        If None, the identity matrix is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.total_features = 4 * 2 * self.n_qubits  # 4 layers * 2 features per qubit (e.g., 80 for 10 qubits)
        if P is None:
            self.P = np.eye(self.total_features)
        else:
            if P.shape != (self.total_features, self.total_features):
                raise ValueError(f"Projection matrix P must have shape ({self.total_features}, {self.total_features}), but got {P.shape}")
            self.P = P

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Projection with Uniform Cyclic Entanglement Map.
        
        The input vector x (of length 80) is first transformed using the projection x' = P · x.
        The transformed vector is divided into 4 layers, each with 20 features. In each layer, every qubit encodes a pair
        of features: the first feature is applied with an Rz rotation and the second with an Rx rotation, both scaled by π·α.
        Finally, a fixed cyclic entanglement block is applied using CNOT gates that connect each qubit to its immediate neighbor
        (with wrap-around).
        
        Args:
            x (np.ndarray): Input data sample as a 1D numpy array of length 80.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Apply the fixed projection: x' = P · x
        x_projected = np.dot(self.P, x)
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding for each qubit in this layer
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature of the pair (for Rz rotation)
                idx_rx = base_offset + 2 * qubit + 1   # Second feature of the pair (for Rx rotation)
                angle_rz = np.pi * self.alpha * x_projected[idx_rz]
                angle_rx = np.pi * self.alpha * x_projected[idx_rx]
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Apply fixed cyclic entanglement: connect each qubit to its neighbor (with wrap-around)
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
