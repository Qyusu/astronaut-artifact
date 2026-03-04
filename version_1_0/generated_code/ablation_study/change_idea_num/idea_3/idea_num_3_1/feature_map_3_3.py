import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SelectiveInterLayerDualAxisMap(BaseFeatureMap):
    """Selective Inter-layer Dual-Axis Map.

    This feature map segments an 80-dimensional dataset (typically reduced via PCA) into 4 sequential layers.
    Each layer is assigned to a 10-qubit subsystem and encodes 20 features (2 per qubit) using fixed rotations.
    For every qubit, a fixed Rz rotation is applied followed by an Rx rotation, with rotation angles given by
    π · α * feature, where α is a calibrated scaling factor. After the local encoding step, each layer
    applies a cyclic ring of CNOT gates to generate intra-layer entanglement.
    To introduce global correlations in a controlled manner and avoid excessive mixing,
    a selective inter-layer entanglement block is applied:
      - Between layers 1 and 2 (Group 1).
      - Between layers 3 and 4 (Group 2).

    The overall circuit is constructed as follows:
      |Φ(x)⟩ = [ (∏(l=1 to 2) U_ring^(l) ( ⊗_(j=1)^(10) { Rz(π·α * x_{2((l-1)*10+j)-1})
                                                       Rx(π·α * x_{2((l-1)*10+j)}) } )) U_CZ^(1,2) ]
              × [ (∏(l=3 to 4) U_ring^(l) ( ⊗_(j=1)^(10) { Rz(π·α * x_{2((l-1)*10+j)-1})
                                                       Rx(π·α * x_{2((l-1)*10+j)}) } )) U_CZ^(3,4) ] |0⟩

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for rotation angles, such that each rotation angle = π * alpha * feature.
                                   Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Selective Inter-layer Dual-Axis Map.
        
        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Calibration factor for scaling the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective Inter-layer Dual-Axis Map.
        
        The input vector x is a 1D NumPy array with 80 normalized features. These features are segmented into 4 layers (20 features per layer).
        In each layer, every qubit encodes 2 features using fixed rotations: an Rz rotation (angle = π * alpha * feature)
        followed by an Rx rotation (angle = π * alpha * feature). After the local encoding, a cyclic ring entanglement block
        is applied via CNOT gates to link neighboring qubits. Then, selective inter-layer entanglement is introduced by
        applying fixed CZ gate blocks between layers 1 & 2 and between layers 3 & 4.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features: int = 80
        if len(x) != total_features:
            raise ValueError(f"Input feature vector length must be {total_features}, but got {len(x)}.")
        
        num_layers: int = 4
        features_per_layer: int = 2 * self.n_qubits  # 20 features per layer for 10 qubits
        
        # Process Group 1: layers 1 and 2 (0-indexed layers 0 and 1)
        for layer in range(0, 2):
            base_offset: int = layer * features_per_layer
            # Local encoding: each qubit receives a fixed Rz rotation followed by an Rx rotation
            for qubit in range(self.n_qubits):
                idx_rz: int = base_offset + 2 * qubit      # Feature for Rz rotation
                idx_rx: int = base_offset + 2 * qubit + 1  # Feature for Rx rotation
                qml.RZ(phi=np.pi * self.alpha * x[idx_rz], wires=qubit)
                qml.RX(phi=np.pi * self.alpha * x[idx_rx], wires=qubit)
            
            # Intra-layer cyclic ring entanglement: apply CNOT between each qubit and its neighbor
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
        
        # Selective inter-layer entanglement between layers 1 and 2 (Group 1)
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.CZ(wires=[i, i + 1])
        
        # Process Group 2: layers 3 and 4 (0-indexed layers 2 and 3)
        for layer in range(2, 4):
            base_offset: int = layer * features_per_layer
            for qubit in range(self.n_qubits):
                idx_rz: int = base_offset + 2 * qubit
                idx_rx: int = base_offset + 2 * qubit + 1
                qml.RZ(phi=np.pi * self.alpha * x[idx_rz], wires=qubit)
                qml.RX(phi=np.pi * self.alpha * x[idx_rx], wires=qubit)
            
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
        
        # Selective inter-layer entanglement between layers 3 and 4 (Group 2)
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.CZ(wires=[i, i + 1])
