import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ProjectionWithFixedScalingAndUniformDualRingEntanglementMap(BaseFeatureMap):
    """Projection with Fixed Scaling and Uniform Dual-Ring Entanglement Map.

    This feature map implements a fixed, non-trainable encoding of an 80-dimensional input vector x.
    First, a fixed projection matrix P (e.g., obtained via PCA, Hadamard, or DCT) is applied to x, yielding a
    transformed vector x' = P · x. An optional normalization step (using min–max scaling) ensures that the distribution
    of x aligns with the offline calibrated scaling factor π·α. The normalized, projected vector is then evenly divided
    into 4 layers, each corresponding to a 10-qubit register (20 features per layer, or 2 features per qubit in sequential order).
    Within each layer, for each qubit the first feature is used to drive an Rz rotation (angle = π·α * feature),
    and the second feature drives an Rx rotation (angle = π·α * feature). Finally, a dual-ring entanglement block
    is applied: the first ring implements a cyclic entanglement by applying CNOT gates between adjacent qubits, and the
    second ring connects each qubit to its next-nearest neighbor, both using modulo arithmetic. This architecture
    leverages fixed scaling and structured entanglement to achieve robust, linear encoding suitable for NISQ devices.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Base scaling factor for rotation angles; the effective rotation is computed as π * alpha * feature.
                                   Defaults to 1.0.
        P (np.ndarray, optional): A fixed projection matrix of shape (total_features, total_features), where
                                   total_features = 4 * 2 * n_qubits (typically 80 for a 10-qubit simulator).
                                   If None, the identity matrix is used. Defaults to None.
        normalize (bool, optional): If True, perform min–max normalization on the projected vector x' before encoding.
                                    Defaults to True.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, P: np.ndarray = None, normalize: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.normalize = normalize
        # Total number of features = 4 layers * 2 features per qubit * n_qubits
        self.total_features = 4 * 2 * self.n_qubits
        if P is None:
            self.P = np.eye(self.total_features)
        else:
            if P.shape != (self.total_features, self.total_features):
                raise ValueError(f"Projection matrix P must have shape ({self.total_features}, {self.total_features}), but got {P.shape}")
            self.P = P

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Projection with Fixed Scaling and Uniform Dual-Ring Entanglement Map.

        Args:
            x (np.ndarray): A 1D numpy array of length {total_features} (typically 80) representing the input features.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")

        # Step 1: Apply the fixed projection: x' = P · x
        x_projected = np.dot(self.P, x)

        # Step 2: Optionally normalize the projected vector using min–max normalization
        if self.normalize:
            min_val = np.min(x_projected)
            max_val = np.max(x_projected)
            if np.isclose(max_val, min_val):
                x_norm = np.zeros_like(x_projected)
            else:
                x_norm = (x_projected - min_val) / (max_val - min_val)
        else:
            x_norm = x_projected

        # Step 3: Divide the normalized projected vector into 4 layers; each layer has 2*n_qubits features
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # e.g., 20 features per layer

        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: for each qubit, assign a pair of sequential features
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature for Rz rotation
                idx_rx = base_offset + 2 * qubit + 1   # Second feature for Rx rotation
                angle_rz = np.pi * self.alpha * x_norm[idx_rz]
                angle_rx = np.pi * self.alpha * x_norm[idx_rx]
                # Apply the rotations (Rz then Rx as per fixed ordering)
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Step 4: Apply uniform dual-ring entanglement in the current layer
            # First ring: cyclic entanglement connecting each qubit to its immediate neighbor
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_qubit])
            # Second ring: cyclic entanglement connecting each qubit to its next-nearest neighbor
            for j in range(self.n_qubits):
                next2 = (j + 2) % self.n_qubits
                qml.CNOT(wires=[j, next2])
