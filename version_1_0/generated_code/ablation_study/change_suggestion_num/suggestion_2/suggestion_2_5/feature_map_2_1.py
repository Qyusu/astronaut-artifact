import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# This implementation of the Global-Local Alternating Feature Map is designed for a 10‐qubit simulator.
# The circuit encodes an 80-dimensional feature vector split into 8 groups (layers) of 10 features each.
# In each layer, if the layer index is even, the features are encoded using RY rotations, and if odd via RX rotations,
# with the rotation angle given by π times the feature value. Immediately after the local rotations,
# a cyclic pattern of CZ gates is applied to entangle neighboring qubits. Finally, an additional global entanglement
# step applies a cyclic CZ entanglement among 8 representative qubits (here chosen as wires 0 to 7) to capture
# global correlations across the full feature space.


class SeedFeatureMap(BaseFeatureMap):
    """
    Global-Local Alternating Feature Map.
    
    This feature map encodes 80 PCA features into a 10-qubit circuit by decomposing the feature vector into 8 groups
    of 10 features. For each layer l (l = 0, 1, …, 7), if l is even the features are encoded via RY rotations
    and if l is odd via RX rotations (with rotation angle = π * feature_value). After the local rotations
    a cyclic pattern of CZ gates is applied to entangle neighboring qubits within the layer.
    After processing all layers, a global entanglement subroutine applies cyclic CZ gates across the representative
    qubits (here, chosen as wires 0 to 7) to capture correlations across the entire feature space.
    
    Note: This implementation assumes the input feature vector x has shape (80,) and that the underlying quantum
    device uses 10 qubits.
    
    Args:
        BaseFeatureMap: Parent class for feature maps.
    """
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Global-Local Alternating Feature Map.
        
        Args:
            n_qubits (int): number of qubits (should be 10 for this feature map design)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8
        self.n_features_per_layer: int = 10  # since 80 PCA features = 8 groups × 10 features

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Global-Local Alternating Feature Map.
        
        The 80-dimensional input vector is segmented into 8 groups of 10 features. For each layer, the 10 features
        are encoded on the 10 qubits using either RY (even layers) or RX (odd layers) rotations with angle π*x.
        Then, a cyclic entanglement using CZ gates is applied among the 10 qubits. After processing all layers, a
        global entanglement is applied across 8 representative qubits (wires 0 through 7) using cyclic CZ gates.
        
        Args:
            x (np.ndarray): input data (80-dimensional vector, shape (80,))
        """
        # Loop over each layer (group of 10 features)
        for layer in range(self.n_layers):
            start_idx: int = layer * self.n_features_per_layer
            # Local rotation encoding on all qubits
            for qubit in range(self.n_qubits):
                angle: float = np.pi * x[start_idx + qubit]
                if layer % 2 == 0:
                    # Even layers: encode with RY rotations
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    # Odd layers: encode with RX rotations
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply cyclic CZ gates to entangle neighboring qubits within the layer
            for i in range(self.n_qubits):
                next_wire: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_wire])
        
        # Global entanglement step
        # Select representative qubits from each layer. Here we assume the representative from layer l is stored on wire l,
        # for l = 0, ..., 7 (note: the device has 10 qubits, so we use wires 0 to 7 for global entanglement).
        for i in range(self.n_layers):
            next_rep: int = (i + 1) % self.n_layers  # cyclic connection among representatives
            qml.CZ(wires=[i, next_rep])
