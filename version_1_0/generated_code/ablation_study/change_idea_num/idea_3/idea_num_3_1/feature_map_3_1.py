import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SimplifiedLocalDualAxisMap(BaseFeatureMap):
    """Simplified Local Dual-Axis Map.

    This feature map divides 80 PCA-reduced features evenly into 4 layers, with each layer providing 20 features
    to a 10-qubit subsystem. In each layer, every qubit encodes 2 features via a fixed rotation sequence:
      an Rz rotation (encoding one feature) is applied first, followed by an Rx rotation (encoding the second feature).
    Both rotation angles are given by π · α multiplied by the corresponding normalized feature values.
    After these local rotations, a cyclic ring entanglement block is applied using CNOT gates, which
    connects each qubit to its neighbor (with wrap-around), thereby mixing the feature information locally.
    This non-trainable encoding strategy is robust for classification tasks on NISQ devices.

    The circuit is constructed as:
      |Φ(x)⟩ = ∏(l=1 to 4)[ U_ring^(l) ( ⊗(j=1 to 10) { Rz(π·α · x_{2((l-1)*10+j)-1})
                                                   Rx(π·α · x_{2((l-1)*10+j)}) } )] |0⟩
    where the features for qubit j in layer l (using 1-indexing) are taken from the input vector
    as follows (converted to 0-indexing):
      - For layer L (0-indexed), and qubit j (0-indexed):
            feature for Rz: x[2*(10*L + j)]
            feature for Rx: x[2*(10*L + j) + 1]

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for rotations, so that each rotation angle = π * alpha * feature.
                                   Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Simplified Local Dual-Axis Map.
        
        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Calibration factor for scaling the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Local Dual-Axis Map.
        
        The input vector x is a 1D NumPy array with 80 normalized features. These features are divided into 4 layers,
        each providing 20 features (2 per qubit for a 10-qubit subsystem). In each layer, a local encoding is performed
        by applying an Rz rotation followed by an Rx rotation per qubit, with rotation angles computed as π * alpha * feature.
        Subsequently, a cyclic ring entanglement block is applied using CNOT gates between neighboring qubits (with wrap-around).
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        required_features_per_layer: int = 2 * self.n_qubits  # 2 features per qubit, 10 qubits per layer gives 20 features per layer
        total_required_features: int = required_features_per_layer * 4  # 4 layers total
        if len(x) != total_required_features:
            raise ValueError(f"Input feature vector length must be {total_required_features}, but got {len(x)}.")
        
        num_layers: int = 4
        
        # Process each of the 4 layers sequentially
        for layer in range(num_layers):
            base_offset: int = layer * required_features_per_layer
            
            # Local encoding on each qubit in the layer
            for qubit in range(self.n_qubits):
                # Compute indices for the two features allocated to this qubit
                idx_rz: int = base_offset + 2 * qubit      # Feature for the Rz rotation
                idx_rx: int = base_offset + 2 * qubit + 1  # Feature for the Rx rotation
                
                # Apply Rz rotation first, then Rx rotation
                qml.RZ(phi=np.pi * self.alpha * x[idx_rz], wires=qubit)
                qml.RX(phi=np.pi * self.alpha * x[idx_rx], wires=qubit)
            
            # Intra-layer cyclic ring entanglement: apply CNOT gates in a ring topology
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
