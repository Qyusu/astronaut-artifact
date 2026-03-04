import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedHubStarEntanglementMap(BaseFeatureMap):
    """Fixed-Hub Star Entanglement Map.

    This feature map partitions an 80-dimensional PCA-reduced feature vector into 4 layers, each mapped onto a 10-qubit
    subsystem. In each layer, every qubit encodes two features in a fixed sequential order: the first feature is
    used for an Rz rotation (angle = π·α times the feature value) and the second feature is used for an Rx rotation
    (angle = π·α times the feature value). Instead of a cyclic entanglement scheme, a star topology is employed
    where a fixed hub—chosen as qubit 1 (i.e. index 0 in Python)—is connected via CNOT gates to all other qubits
    in that layer. This fixed, predetermined hub structure maintains low circuit depth and ensures robust local
    mixing while preserving the fidelity of the feature encoding.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for rotation angles. Each rotation angle is computed as π * alpha * feature.
                                   Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Fixed-Hub Star Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        # Total features: 4 layers * (2 features per qubit) * (n_qubits) = 4 * 2 * n_qubits
        self.total_features = 4 * 2 * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fixed-Hub Star Entanglement Map.
        
        The input x is a 1D numpy array of 80 features. It is divided uniformly into 4 layers (20 features per layer).
        In each layer, for each qubit, the first feature of the assigned pair is encoded via an Rz rotation and the
        second feature via an Rx rotation, with rotation angles computed as π * alpha * feature_value.
        After local encoding in the layer, a star entanglement block is applied where the hub qubit (qubit 0) is
        connected to all other qubits via CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}.")
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        # Process each of the 4 layers sequentially
        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Fixed sequential pairing: first feature for Rz, second for Rx
                idx_rz = base_offset + 2 * qubit       # In 1-indexed math this is x_{2((l-1)*10+j)-1}
                idx_rx = base_offset + 2 * qubit + 1   # In 1-indexed math this is x_{2((l-1)*10+j)}
                angle_rz = np.pi * self.alpha * x[idx_rz]
                angle_rx = np.pi * self.alpha * x[idx_rx]

                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Star entanglement: designate qubit 0 as the hub and connect it to all other qubits
            for j in range(1, self.n_qubits):
                qml.CNOT(wires=[0, j])
