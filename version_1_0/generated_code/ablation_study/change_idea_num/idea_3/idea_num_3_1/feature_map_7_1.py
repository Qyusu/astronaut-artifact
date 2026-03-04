import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedDualRingCyclicMap(BaseFeatureMap):
    """Enhanced Dual-Ring Cyclic Map.

    This feature map divides an 80-dimensional PCA feature vector uniformly into 4 layers,
    each mapped onto a 10-qubit subsystem (i.e., 20 features per layer, 2 features per qubit).
    In each layer, every qubit encodes 2 features in a fixed sequential order: the first feature is
    encoded via an Rz rotation with an angle equal to π·α times its value, and the second feature is
    encoded via an Rx rotation with an angle equal to π·α times its value. To enhance local entanglement,
    a dual-ring topology is applied: first, a cyclic ring of CNOT gates connects each qubit to its immediate
    neighbor, and then a second cyclic ring connects each qubit to its next-nearest neighbor (using modulo
    arithmetic). The offline calibrated, fixed scaling factor π·α ensures robustness across diverse data samples.
    
    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Enhanced Dual-Ring Cyclic Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        # Total expected features: 4 layers * 2 features per qubit * n_qubits (e.g., 4*2*10 = 80)
        self.total_features = 4 * 2 * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Dual-Ring Cyclic Map.
        
        The input x is a 1D NumPy array of 80 features. It is divided into 4 layers (20 features per layer).
        In each layer, for each qubit, the first feature (from the sequential pair) is encoded via an Rz rotation
        and the second feature is encoded via an Rx rotation, with rotation angles given by π·α times the
        corresponding feature values. After local encoding, a dual-ring entanglement block is applied:
          - First, a cyclic ring of CNOT gates connects each qubit to its immediate neighbor.
          - Second, a cyclic ring of CNOT gates connects each qubit to its next-nearest neighbor.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")

        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer

        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: for each qubit in the layer
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature for Rz rotation
                idx_rx = base_offset + 2 * qubit + 1   # Second feature for Rx rotation
                angle_rz = np.pi * self.alpha * x[idx_rz]
                angle_rx = np.pi * self.alpha * x[idx_rx]
                # Apply the rotations: Rz then Rx (ensuring linear, non-trainable encoding)
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Dual-ring intra-layer entanglement
            # First ring: immediate neighbor entanglement
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            # Second ring: next-nearest neighbor entanglement
            for i in range(self.n_qubits):
                next2 = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, next2])
