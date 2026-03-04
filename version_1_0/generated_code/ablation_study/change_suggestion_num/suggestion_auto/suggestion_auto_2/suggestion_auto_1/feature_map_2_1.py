import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Alternating Axis Layered Reuploading Feature Map (Trial 2)
    
    This feature map encodes an 80-dimensional input, divided into 8 layers of 10 features each.
    For each layer, the 10 qubits are subjected to three sequential rotations. For 1-indexed odd layers,
    the rotations are applied in the order RX, RY, RZ, while for 1-indexed even layers, they are applied
    in the order RY, RZ, RX. A ladder entangler (sequential CNOTs linking adjacent qubits) introduces nonlocal
    correlations, with an optional reverse entangler to boost interactions further.
    
    Args:
        BaseFeatureMap (_type_): Base feature map class.
    """

    def __init__(self, n_qubits: int, scale: float = 1.0, reverse: bool = False) -> None:
        """Initialize the Alternating Axis Layered Reuploading Feature Map.
        
        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this design).
            scale (float, optional): Scaling factor for the rotation angles, applied multiplicatively. Defaults to 1.0.
            reverse (bool, optional): Whether to apply a reversed ladder entangler. Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale
        self.reverse: bool = reverse

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Alternating Axis Layered Reuploading Feature Map.
        
        The input data is divided into 8 layers, each containing 10 features.
        Within each layer, every qubit is rotated based on its corresponding feature value.
        For odd layers (1, 3, 5, 7), rotations are applied in the order RX, RY, RZ.
        For even layers (2, 4, 6, 8), the rotations are applied in the order RY, RZ, RX.
        After encoding the features, a ladder entangler is applied via sequential CNOT gates connecting adjacent qubits.
        An optional reverse sequence of CNOT operations can also be applied if specified.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        n_layers: int = 8  # Since 80 features / 10 qubits = 8 layers
        
        for layer in range(n_layers):
            # Encode features for the current layer on each qubit
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                # Calculate rotation angle: 2π multiplied by the normalized feature value and scaling factor
                angle: float = 2 * np.pi * x[feature_index] * self.scale
                
                # For 1-indexed odd layers (layer index even): apply RX, then RY, then RZ
                if layer % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                # For 1-indexed even layers (layer index odd): apply RY, then RZ, then RX
                else:
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply ladder entangler: CNOT gates linking adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Optionally, apply a reversed ladder entangler if specified
            if self.reverse:
                for q in reversed(range(self.n_qubits - 1)):
                    qml.CNOT(wires=[q + 1, q])
