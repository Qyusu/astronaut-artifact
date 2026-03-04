import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedBlockRotationFeatureMap(BaseFeatureMap):
    """Enhanced Block Rotation with Cross-Layer Entanglement Feature Map.

    This feature map divides the 80-dimensional PCA-reduced MNIST input into
    eight consecutive blocks of 10 features. For each block, every feature is
    linearly scaled by 2π and used as the rotation angle for an RY gate on one
    of the 10 qubits. Immediately following the rotations in a block, a local
    CNOT ladder is applied to entangle the qubits. Furthermore, after every two
    blocks, a global entanglement layer is inserted using a fixed pattern of
    Controlled-Z (CZ) gates, entangling non-adjacent qubits. 
    
    The overall circuit comprises fixed, non-trainable linear encodings and
    entangling operations. Although the conceptual design does not depend on the
    number of qubits, this implementation is configured for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scale_factor: float = 2 * np.pi) -> None:
        """Initialize the Enhanced Block Rotation feature map.
        
        Args:
            n_qubits (int): Number of qubits; must be 10 for this feature map.
            scale_factor (float, optional): Factor to scale input features. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale_factor: float = scale_factor

        # Ensure the feature map is used on a 10-qubit simulator
        if self.n_qubits != 10:
            raise ValueError("EnhancedBlockRotationFeatureMap is designed for 10 qubits.")

        # Predefined global entanglement patterns for 10 qubits. Each inner list
        # corresponds to the set E_k of qubit pairs for a global entanglement layer
        # applied after every two blocks.
        self.global_entanglement_patterns = [
            [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)],   # After block 2
            [(0, 7), (1, 8), (2, 9), (3, 5), (4, 6)],   # After block 4
            [(0, 8), (1, 9), (2, 5), (3, 6), (4, 7)],   # After block 6
            [(0, 9), (1, 5), (2, 6), (3, 7), (4, 8)]    # After block 8
        ]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The input 80-dimensional vector is divided into eight blocks of 10 features.
        For each block, an RY rotation gate is applied on each qubit with a rotation
        angle of 2π multiplied by the corresponding feature value. A local CNOT
        ladder follows to entangle adjacent qubits. After every two blocks, a global
        entanglement layer is applied using a predetermined pattern of CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features (shape (80,)).")
        
        num_blocks: int = 8
        features_per_block: int = 10
        
        # Process the input in blocks
        for block_idx in range(num_blocks):
            start_index: int = block_idx * features_per_block
            end_index: int = start_index + features_per_block
            block_features: np.ndarray = x[start_index:end_index]
            
            # Apply RY rotations on each qubit using scaled feature values
            for qubit in range(self.n_qubits):
                angle: float = self.scale_factor * block_features[qubit]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply a local entanglement layer using a CNOT ladder
            for control in range(self.n_qubits - 1):
                target: int = control + 1
                qml.CNOT(wires=[control, target])
            
            # After every two blocks, insert a global entanglement layer
            if block_idx % 2 == 1:
                # Determine which global entanglement pattern to apply
                pattern_index: int = block_idx // 2
                current_pattern = self.global_entanglement_patterns[pattern_index]
                for pair in current_pattern:
                    qml.CZ(wires=list(pair))
