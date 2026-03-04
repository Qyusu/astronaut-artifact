import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedButterflyBlockRotationFeatureMap(BaseFeatureMap):
    """
    Refined Butterfly Block Rotation with Dual Global Entanglement and Terminal R_z Adjustment
    
    This quantum feature map encodes an 80-dimensional input (assumed to be normalized in [0, 1])
    into a 10-qubit circuit. The encoding proceeds by partitioning the input into eight blocks
    of 10 features each. For each block, every feature is scaled by 2π and encoded on its corresponding
    qubit through successive R_y and R_z rotations. A CNOT ladder is then applied to establish intra-block
    correlations followed by a butterfly CZ layer that redistributes entanglement in a hierarchical pattern.
    The eight blocks are grouped into four groups (each consisting of two blocks), and after processing
    each group a group-specific global CZ entanglement layer is applied. After all groups are executed,
    a final global entanglement layer (using a predetermined butterfly connectivity pattern) is applied.
    Finally, a terminal R_z rotation is applied on each qubit where rotation angles are obtained from a
    fixed linear projection of the input features.
    
    Overall, the circuit implements the following operation:
      Φ(x) = U_{CZ}^{(global2)} [ ∏_{g=1}^{4} ( U_{CZ}^{(global1,g)} ∏_{l∈G_g} ( U_{CZ}^{(butterfly,l)} · E_{CNOT}^{(l)} · ( ⊗_{j=1}^{10} ( R_y(2πx_{10(l-1)+j}) R_z(2πx_{10(l-1)+j}) ) ) ) ) ]
             · (terminal R_z on each qubit) |0⟩^(⊗10)
    
    Note:
      - This feature map is intended for a 10-qubit simulator with an 80-dimensional input.
      - All operations are fixed and non-trainable, implementing a linear encoding of the input features.
    """
    
    def __init__(self, n_qubits: int, projection_seed: int = 42) -> None:
        """Initialize the Refined Butterfly Block Rotation feature map.
        
        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10 qubits.
            projection_seed (int, optional): Seed for reproducible fixed projections. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # This design is intended for a 10-qubit simulator
        if self.n_qubits != 10:
            raise ValueError("RefinedButterflyBlockRotationFeatureMap is designed for 10 qubits.")
        
        # Input dimension is 80 (from PCA) and partitioned into 8 blocks of 10 features each
        self.input_dim: int = 80
        self.n_blocks: int = 8  
        
        # Random generator for fixed projection matrix for terminal R_z adjustment
        rng = np.random.default_rng(projection_seed)
        # Terminal projection matrix of shape (n_qubits, input_dim)
        self.F_terminal = rng.uniform(-1, 1, size=(self.n_qubits, self.input_dim))
        
        # Define the CNOT ladder pattern: entangles qubits sequentially
        self.cnot_ladder = [(i, i + 1) for i in range(self.n_qubits - 1)]
        
        # Define the butterfly CZ layer pattern for each block
        self.butterfly_cz = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        
        # Define four global entanglement layers (one per group of blocks) with fixed butterfly connectivity patterns
        # These patterns are predetermined and reflect hierarchical entanglement
        self.global1_layers = [
            [(0, 3), (1, 4), (2, 5)],  # Global entanglement for group 0
            [(3, 6), (4, 7), (5, 8)],  # Global entanglement for group 1
            [(6, 9), (7, 0), (8, 1)],  # Global entanglement for group 2 (wrapping connectivity)
            [(9, 2), (0, 5), (1, 6)]   # Global entanglement for group 3
        ]
        
        # Define final global entanglement pattern with a butterfly-inspired connectivity
        self.global2 = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The circuit executes the following steps:
          1. The 80-dimensional input is assumed normalized in [0, 1] and partitioned
             into 8 blocks of 10 features each.
          2. For each block:
             a. Each feature is scaled by 2π and encoded on its corresponding qubit through an R_y rotation
                followed immediately by an R_z rotation.
             b. A CNOT ladder is applied to entangle qubits within the block.
             c. A butterfly CZ layer is applied to redistribute entanglement in a hierarchical pattern.
          3. The 8 blocks are organized into 4 groups (each group contains 2 consecutive blocks).
             After processing both blocks in a group, a group-specific global CZ layer is applied.
          4. Two successive global entanglement layers are applied: the group-level global CZ layers (step 3)
             followed by a final global CZ layer with a butterfly connectivity pattern.
          5. Lastly, a terminal R_z rotation is performed on each qubit, with rotation angles computed as
             2π multiplied by a fixed linear projection of the entire input vector.
        
        Args:
            x (np.ndarray): Input data vector with 80 features (shape: (80,)).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features (shape: (80,)), but got {x.shape[0]}.")
        
        # Process the 8 blocks, grouping them into 4 groups (each group has 2 blocks)
        for g in range(4):
            # Determine block indices for current group: 2 blocks per group
            block_indices = [2 * g, 2 * g + 1]
            for blk in block_indices:
                # For each qubit in the circuit, apply R_y and R_z rotations based on the corresponding feature
                # The feature index is computed as: blk * 10 + qubit index
                for qubit in range(self.n_qubits):
                    feature_index = blk * self.n_qubits + qubit
                    angle = 2 * np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                
                # Apply a CNOT ladder to entangle qubits within the block
                for ctrl, target in self.cnot_ladder:
                    qml.CNOT(wires=[ctrl, target])
                
                # Apply the butterfly CZ layer for this block
                for pair in self.butterfly_cz:
                    qml.CZ(wires=list(pair))
            
            # After processing the two blocks in the current group, apply a group-specific global CZ entanglement layer
            for pair in self.global1_layers[g]:
                qml.CZ(wires=list(pair))
        
        # Apply the final global entanglement layer
        for pair in self.global2:
            qml.CZ(wires=list(pair))
        
        # Apply terminal R_z rotation on each qubit
        # The rotation angle for each qubit is computed by a fixed linear projection of the entire input vector
        for qubit in range(self.n_qubits):
            proj_value = np.dot(self.F_terminal[qubit], x)
            terminal_angle = 2 * np.pi * proj_value
            qml.RZ(phi=terminal_angle, wires=[qubit])
