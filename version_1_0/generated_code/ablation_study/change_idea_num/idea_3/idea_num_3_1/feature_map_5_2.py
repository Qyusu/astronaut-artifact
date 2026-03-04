import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformSequentialDualAxisMap(BaseFeatureMap):
    """Uniform Sequential Dual-Axis Map.

    This feature map adopts a minimalistic yet robust design by first normalizing the input data so that all 80 PCA-reduced
    features lie within a bounded range. The normalized vector is then divided uniformly into 4 layers, each controlling
    a 10-qubit subsystem (i.e., 20 features per layer, 2 features per qubit). For each qubit, the first feature (from
    the sequential pair) is encoded via an Rz rotation with an angle equal to π·α times its normalized value, and the
    second feature is encoded via an Rx rotation with the same scaling factor. After the local rotations, a cyclic ring
    entanglement block is applied using CNOT gates arranged in a closed loop, ensuring controlled local feature mixing.

    Args:
        n_qubits (int): Number of qubits per layer. Defaults to 10.
        alpha (float): Scaling factor for the rotation angles. The rotations are implemented as π * alpha * feature_value.
                       Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Uniform Sequential Dual-Axis Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Sequential Dual-Axis Map.
        
        The input x is a 1D NumPy array with 80 features. It is first normalized using z-score normalization to obtain
        a bounded feature vector x̃. The normalized features are then split into 4 layers (20 features per layer).
        Within each layer, for each qubit (indexed from 0 to 9), a pair of adjacent features is assigned:
          - The first feature is encoded with an Rz rotation (angle = π * alpha * feature),
          - The second feature is encoded with an Rx rotation (angle = π * alpha * feature).
        After the local encoding on all qubits in a layer, a cyclic ring entanglement block is applied by
        connecting each qubit with its neighbor (using a wrap-around).
        
        Args:
            x (np.ndarray): Input data sample (80-dimensional vector).
        """
        required_features = 4 * 2 * self.n_qubits  # 4 layers * 2 features per qubit * n_qubits (e.g., 4*2*10 = 80)
        if len(x) != required_features:
            raise ValueError(f"Input feature vector length must be {required_features}, but got {len(x)}.")
        
        # z-score normalization
        mean = np.mean(x)
        std = np.std(x)
        if std < 1e-8:
            std = 1e-8
        x_norm = (x - mean) / std
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        # Process each layer sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: each qubit receives a pair of features
            for qubit in range(self.n_qubits):
                # Calculate indices for the two features (using 0-indexing)
                idx_feature = base_offset + 2 * qubit
                feature_rz = x_norm[idx_feature]      # First feature for Rz rotation
                feature_rx = x_norm[idx_feature + 1]    # Second feature for Rx rotation
                
                # Apply Rz and Rx rotations with angles scaled by π·alpha
                qml.RZ(phi=np.pi * self.alpha * feature_rz, wires=qubit)
                qml.RX(phi=np.pi * self.alpha * feature_rx, wires=qubit)
            
            # Intra-layer cyclic ring entanglement: apply CNOT gates between neighboring qubits
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
