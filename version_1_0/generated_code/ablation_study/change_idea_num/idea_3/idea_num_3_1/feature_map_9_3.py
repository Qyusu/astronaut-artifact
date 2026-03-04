import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProjectionWithCalibratedScalingAndStandardCyclicEntanglement(BaseFeatureMap):
    """Projection with Calibrated Scaling and Standard Cyclic Entanglement.

    This feature map transforms an 80-dimensional input vector x by applying a fixed projection matrix P (obtained via PCA),
    yielding x' = P · x. A robust normalization is then performed on the projected vector. Furthermore, the rotation scaling
    factor is dynamically calibrated using a robust statistical measure (the median absolute deviation) computed from x',
    ensuring that the subsequent rotations fall within an optimal range for the quantum hardware. The calibrated,
    normalized vector is evenly divided into 4 layers, each corresponding to a 10-qubit register (i.e., 20 features per layer
    with 2 features per qubit). In each layer, every qubit first applies an Rz rotation using the first feature of its pair
    (angle = π·α_calibrated·feature) and then an Rx rotation using the second feature (angle = π·α_calibrated·feature).
    Finally, a standard cyclic entanglement block is applied by executing CNOT gates connecting each qubit to its immediate
    neighbor (with wrap-around). This fixed, linear, and non-trainable encoding strategy leverages robust calibration and
    structured entanglement to provide a quantum feature map suitable for classification tasks on NISQ devices.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Base scaling factor used in calibration. The effective rotation scales as π * alpha_calibrated.
                                   Defaults to 1.0.
        P (np.ndarray, optional): A fixed projection matrix of shape (total_features, total_features), where
                                   total_features = 4 * 2 * n_qubits (typically 80 for 10 qubits). If None, the identity
                                   matrix is used. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, P: np.ndarray = None) -> None:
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
        """Construct the quantum circuit for the Projection with Calibrated Scaling and Standard Cyclic Entanglement Map.
        
        The input vector x (of length 80) is first transformed via the projection x' = P·x. A robust calibration of the rotation
        scaling factor is then performed using the median absolute deviation (MAD) of x'. Next, min–max normalization is applied to
        x' to obtain a uniformly scaled feature vector. The normalized vector is divided into 4 layers (each with 20 features),
        and in each layer, every qubit encodes a pair of features by applying an Rz rotation (using the first feature) followed by
        an Rx rotation (using the second feature), with rotation angles computed as π * calibrated_alpha * feature_value.
        Finally, a cyclic entanglement block is applied via CNOT gates connecting each qubit to its immediate neighbor.
        
        Args:
            x (np.ndarray): Input feature vector of length {total_features}.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Step 1: Apply the fixed projection: x' = P · x
        x_projected = np.dot(self.P, x)
        
        # Step 2: Robust calibration of the scaling factor using the median absolute deviation (MAD)
        median_val = np.median(x_projected)
        mad = np.median(np.abs(x_projected - median_val))
        # Avoid division by zero; use a small epsilon if mad is zero
        epsilon = 1e-8
        calibrated_alpha = self.alpha / (mad + epsilon)
        
        # Step 3: Min–max normalization of x_projected
        min_val = np.min(x_projected)
        max_val = np.max(x_projected)
        if np.isclose(max_val, min_val):
            x_norm = np.zeros_like(x_projected)
        else:
            x_norm = (x_projected - min_val) / (max_val - min_val)
        
        # Step 4: Divide x_norm into 4 layers and apply local encoding and cyclic entanglement
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: for each qubit in the current layer
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature of the pair for Rz rotation
                idx_rx = base_offset + 2 * qubit + 1   # Second feature of the pair for Rx rotation
                angle_rz = np.pi * calibrated_alpha * x_norm[idx_rz]
                angle_rx = np.pi * calibrated_alpha * x_norm[idx_rx]
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Standard cyclic entanglement: apply CNOT gates connecting each qubit to its immediate neighbor
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
