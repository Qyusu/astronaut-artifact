import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class EnhancedGlobalBridgeRotationalMap(BaseFeatureMap):
    """Enhanced Global Bridge Rotational Map.

    This feature map divides 80 normalized input features into 4 layers. Each layer encodes 20 features onto a 10-qubit register,
    where each qubit is encoded with 2 features using a dual-axis rotation scheme. The rotation order alternates across layers:
      - In odd layers (Layer 1 and 3): apply Rz followed by Rx.
      - In even layers (Layer 2 and 4): apply Rx followed by Rz.
    Each rotation uses an angle computed as π · α · feature, where α is a calibrated scaling factor. 
    After the rotation-based encoding, each layer undergoes intra-layer cyclic ring entanglement via CNOT gates,
    followed by a global bridge entanglement block that applies fixed CZ gates connecting each qubit with a predetermined partner
    (specifically, qubit j is connected with qubit ((j+5) mod 10)), thereby establishing long-range correlations.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Enhanced Global Bridge Rotational Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for rotations, where each rotation angle is π * alpha * feature.
                                       Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Global Bridge Rotational Map.
        
        The input vector x is assumed to be a one-dimensional NumPy array with 80 normalized features.
        These features are divided into 4 layers (20 features per layer). For each layer:
          - Each qubit encodes 2 features (for qubit j, using features at indices 20*l + 2*j and 20*l + 2*j + 1).
          - In odd layers (layer 1 and 3, corresponding to 0-indexed layers 0 and 2), the qubit undergoes:
                Rz(π * alpha * feature1) followed by Rx(π * alpha * feature2).
          - In even layers (layer 2 and 4, corresponding to 0-indexed layers 1 and 3), the qubit undergoes:
                Rx(π * alpha * feature1) followed by Rz(π * alpha * feature2).
          - After the local rotations, intra-layer cyclic ring entanglement is applied via CNOT gates between each qubit and its neighbor.
          - Then, a global bridge entanglement block is applied by executing CZ gates connecting qubit j with qubit ((j+5) mod 10),
            implemented once per unique pair.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        required_features_per_layer: int = 2 * self.n_qubits  # 20 features per layer
        total_features: int = required_features_per_layer * 4    # 80 features in total
        if len(x) != total_features:
            raise ValueError(f"Input feature vector length must be {total_features}, but got {len(x)}.")
        
        num_layers: int = 4
        
        for layer in range(num_layers):
            base_offset: int = layer * required_features_per_layer
            
            # Local dual-axis rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_idx1: int = base_offset + 2 * qubit
                feature_idx2: int = base_offset + 2 * qubit + 1
                
                # For 0-indexed layer: even index corresponds to odd layers (1 and 3): Rz then Rx
                if layer % 2 == 0:
                    qml.RZ(phi=np.pi * self.alpha * x[feature_idx1], wires=qubit)
                    qml.RX(phi=np.pi * self.alpha * x[feature_idx2], wires=qubit)
                else:
                    qml.RX(phi=np.pi * self.alpha * x[feature_idx1], wires=qubit)
                    qml.RZ(phi=np.pi * self.alpha * x[feature_idx2], wires=qubit)
            
            # Intra-layer cyclic ring entanglement using CNOT gates
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Global bridge entanglement: connect qubit j with qubit ((j+5) mod 10) for unique pairs
            for j in range(self.n_qubits // 2):
                partner: int = (j + self.n_qubits // 2) % self.n_qubits
                qml.CZ(wires=[j, partner])
