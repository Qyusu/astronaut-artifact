import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridReuploadingGlobalStarEntanglementFeatureMap(BaseFeatureMap):
    """
    Hybrid Reuploading with Global-Star Entanglement Feature Map
    
    This feature map encodes an 80-dimensional input by dividing it into blocks and
    reuploading the data multiple times with an interleaved entanglement structure.
    
    The input vector is split into B blocks, where B = 80 / n_qubits. For each block,
    every qubit i is encoded with a reuploading layer consisting of an R_y rotation with
    angle π·x and an R_z rotation with angle 2π·x, where x is the corresponding normalized
    feature value. Immediately after encoding each block, a star entanglement layer is applied
    by designating the first qubit (hub) and entangling it with all other qubits using CZ gates.
    
    After all blocks are processed, a final global entanglement layer is applied by
    entangling every pair of qubits with CZ gates. This sequential interleaving of reuploading
    and entanglement layers enhances the ability of the quantum circuit to capture both local and
    global correlations in the data.
    
    Note: The circuit is designed to work with an 80-dimensional input vector and is typically
    executed on a 10-qubit simulator (yielding 8 blocks, since 80/10 = 8). However, it can in 
    principle be adapted to different numbers of qubits as long as 80 is divisible by n_qubits.
    """

    def __init__(self, n_qubits: int) -> None:
        """
        Initialize the Hybrid Reuploading with Global-Star Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should evenly divide 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure that the 80-dimensional input can be divided evenly among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")

        # Determine the number of blocks in the reuploading scheme
        self.n_blocks: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Reuploading with Global-Star Entanglement Feature Map.

        The circuit performs the following steps:
          1. The 80-dimensional input x is divided into n_blocks (80/n_qubits) blocks.
          2. For each block:
             a. For each qubit i, apply reuploading encoding using R_y and R_z rotations:
                - R_y(π * x_feature) and R_z(2π * x_feature), where x_feature is the corresponding
                  normalized feature from the block.
             b. Apply a star entanglement layer by entangling the hub qubit (qubit 0) with all other qubits
                using CZ gates.
          3. After processing all blocks, apply a global entanglement layer by applying CZ gates between every
             pair of qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each block of features
        for block in range(self.n_blocks):
            # For each qubit, pick its corresponding feature from the current block and apply R_y and R_z rotations
            for i in range(self.n_qubits):
                feature_index = block * self.n_qubits + i
                feature_value = x[feature_index]
                # Apply R_y with angle π * feature_value
                qml.RY(phi=np.pi * feature_value, wires=[i])
                # Apply R_z with angle 2π * feature_value
                qml.RZ(phi=2 * np.pi * feature_value, wires=[i])
            
            # Apply star entanglement: designate qubit 0 as the hub and entangle it with every other qubit
            for i in range(1, self.n_qubits):
                qml.CZ(wires=[0, i])
        
        # Global entanglement layer: apply CZ gates between every unique pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
