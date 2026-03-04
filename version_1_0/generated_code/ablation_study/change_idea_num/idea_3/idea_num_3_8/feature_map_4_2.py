import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingBlockEncodingWithStaticPairingAndUniformNearestNeighborEntanglementFeatureMap(BaseFeatureMap):
    """Overlapping Block Encoding with Static Pairing and Uniform Nearest-Neighbor Entanglement feature map.
    
    This feature map partitions an 80-dimensional normalized input vector into overlapping blocks.
    For example, one can define the blocks such that:
      - Block 1 covers features 1 to 40,
      - Block 2 covers features 21 to 60,
      - Block 3 covers features 41 to 80.
    Within each block, static pairing is performed by grouping sequential features as (x_{2i-1}, x_{2i}).
    Each pair is encoded by first applying a controlled-Rz gate with a rotation angle equal to 2π times the
    first feature, followed by an Ry rotation with an angle of 2π times the second feature.
    After processing all pairs in each block for a given layer, a uniform nearest-neighbor entanglement
    layer is applied across all qubits using CZ gates with periodic boundary conditions.
    This process is repeated over multiple layers (re-uploading layers) to reinforce the encoded information.
    
    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator. Default is 10.
      reps (int): Number of re-uploading layers. Default is 2.
      block_size (int): Size of each block (number of features per block). Default is 40.
      block_shift (int): Shift between consecutive blocks, defining the overlap. Default is 20.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, block_size: int = 40, block_shift: int = 20) -> None:
        """Initialize the Overlapping Block Encoding with Static Pairing and Uniform Nearest-Neighbor Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
            block_size (int, optional): Number of features in each block. Default is 40.
            block_shift (int, optional): Shift between consecutive blocks (defines the overlap). Default is 20.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.block_size: int = block_size
        self.block_shift: int = block_shift
        self.input_size: int = 80  # fixed input dimension

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the overlapping block encoding feature map with static pairing and uniform nearest-neighbor entanglement.
        
        The 80-dimensional input vector is segmented into overlapping blocks. Each block is defined by a starting index
        and spans 'block_size' features. Consecutive blocks overlap by (block_size - block_shift) features. Within each block,
        static pairing is performed by grouping features sequentially as (x[2*i], x[2*i+1]), i = 0, 1, ... , P-1, where P = floor(block_size/2).
        Each pair is encoded by applying a controlled-Rz rotation (angle = 2π * first feature) followed by an Ry rotation
        (angle = 2π * second feature). The pairs from all blocks are mapped onto available qubits in a cyclic manner:
            target_wire = (global_pair_index) mod n_qubits
            control_wire = (global_pair_index + 1) mod n_qubits.
        After the encoding operations for all blocks in a layer, a uniform nearest-neighbor entanglement layer is applied
        using CZ gates with periodic boundary conditions.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0.0, 1.0].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")
        
        # Determine starting indices for overlapping blocks
        block_starts = []
        start = 0
        while start + self.block_size <= self.input_size:
            block_starts.append(start)
            start += self.block_shift
        
        # Repeat for each re-uploading layer
        for rep in range(self.reps):
            global_pair_index = 0  # used to assign pairs to qubits cyclically
            
            # Process each block
            for start in block_starts:
                block = x[start:start + self.block_size]
                block_length = len(block)  # should equal block_size normally
                P = block_length // 2  # number of pairs in this block
                
                for i in range(P):
                    # Static pairing: first element from index 2*i, second element from index 2*i+1
                    first_feature = float(block[2 * i])
                    second_feature = float(block[2 * i + 1])
                    
                    # Compute rotation angles (scaled by 2π)
                    angle_crz = 2 * np.pi * first_feature
                    angle_ry = 2 * np.pi * second_feature
                    
                    # Map pair onto available qubits in a cyclic manner
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits
                    
                    # Apply the controlled-Rz and Ry rotations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                    
                    global_pair_index += 1
            
            # Apply uniform nearest-neighbor entanglement with periodic boundary conditions
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
