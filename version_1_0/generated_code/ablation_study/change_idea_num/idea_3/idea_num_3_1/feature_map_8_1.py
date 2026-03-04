import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OrthogonalPreTransformedMapWithVariedCyclicEntanglement(BaseFeatureMap):
    """Orthogonal Pre-Transformed Map with Varied Cyclic Entanglement.

    This feature map first applies a fixed orthogonal pre-transformation to an 80-dimensional input vector,
    reorienting the feature space so that hidden correlations are enhanced. The transformed vector x' = O·x is then
    evenly divided into 4 layers, each corresponding to a 10-qubit subsystem (20 features per layer, 2 features per qubit).
    Within each layer, the qubits encode the features in a fixed sequential order: each qubit performs an Rz rotation
    with an angle π·α times its first assigned feature, followed by an Rx rotation with an angle π·α times its
    second assigned feature. To boost intra-layer mixing, a cyclic entanglement block is applied with a layer-specific
    shift; specifically, in layer l (with 1-indexing) a shift of s = l - 1 is used so that for each qubit j the operation
    CNOT(q_j, q_{(j + s) mod n_qubits}) is applied. This modest variation in the entanglement pattern across layers
    does not increase circuit depth but adds useful layer-specific variation.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Fixed scaling factor for rotation angles. Each angle is computed as π * alpha * feature_value.
                                   Defaults to 1.0.
        O (np.ndarray, optional): An orthogonal matrix of shape (total_features, total_features) used for precalculation
                                   of the transformed input, where total_features = 4 * 2 * n_qubits.
                                   If None, the identity matrix is used. Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, O: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        # Total number of features must be 4 layers * 2 features per qubit
        self.total_features = 4 * 2 * self.n_qubits
        if O is None:
            # Use the identity matrix as the default orthogonal transformation
            self.O = np.eye(self.total_features)
        else:
            if O.shape != (self.total_features, self.total_features):
                raise ValueError(f"Orthogonal matrix O must have shape ({self.total_features}, {self.total_features}), but got {O.shape}")
            self.O = O

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Orthogonal Pre-Transformed Map with Varied Cyclic Entanglement.
        
        Args:
            x (np.ndarray): A 1D numpy array of length 80 containing the PCA-reduced features.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        # Apply the fixed orthogonal pre-transformation: x' = O·x
        x_transformed = np.dot(self.O, x)
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        for layer in range(num_layers):
            base = layer * features_per_layer
            # Local encoding for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Each qubit encodes a sequential pair of features
                f_rz = x_transformed[base + 2 * qubit]      # First feature for Rz rotation
                f_rx = x_transformed[base + 2 * qubit + 1]  # Second feature for Rx rotation
                angle_rz = np.pi * self.alpha * f_rz
                angle_rx = np.pi * self.alpha * f_rx
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Varied cyclic entanglement: use a layer-specific shift s = layer (0-indexed: layer 0 -> s=0, layer 1 -> s=1, etc.)
            shift = layer  # For layer l (1-indexed, shift = l-1)
            for j in range(self.n_qubits):
                target = (j + shift) % self.n_qubits
                # Avoid self-loop CNOT if shift is 0
                if target != j:
                    qml.CNOT(wires=[j, target])
