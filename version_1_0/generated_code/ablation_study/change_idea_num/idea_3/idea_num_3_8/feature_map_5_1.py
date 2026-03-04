import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformBlockPartitioningWithFixedCyclicShiftsFeatureMap(BaseFeatureMap):
    """Uniform Block Partitioning with Fixed Cyclic Shifts feature map.
    
    This feature map divides an 80-dimensional normalized input vector into disjoint blocks. For example,
    partitioning into 4 blocks yields 20 features per block. Within each block, the features are organized into
    10 successive pairs, e.g., (x₁, x₂), (x₃, x₄), …, (x₁₉, x₂₀). In every re-uploading layer, a fixed cyclic shift
    is applied uniformly within each block. Specifically, for layer l (with l starting at 1) and for block b:

        shift = (δ * (l - 1)) mod (block_size)

    where block_size is the number of features per block (here 20) and δ is a fixed constant (commonly 1).
    With this cyclic shift, the pairing for the i-th pair (with i from 0 to 9) in block b is defined as:

        first element index  = (2*i + shift) mod block_size
        second element index = (2*i + 1 + shift) mod block_size

    Each pair is encoded by applying a controlled-Rz gate with a rotation angle of 2π times the first feature,
    followed by an Ry rotation with an angle of 2π times the second feature. The pairs from all blocks are then mapped
    onto the available qubits in a cyclic manner:

         target_wire  = (global_pair_index) mod n_qubits
         control_wire = (global_pair_index + 1) mod n_qubits

    Finally, a uniform nearest-neighbor entanglement layer is applied using CZ gates with periodic boundary
    conditions. This process is repeated for L re-uploading layers, optionally following a predetermined cyclic shift
    schedule across layers.
    
    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator. Default is 10.
      reps (int): Number of re-uploading layers. Default is 2.
      n_blocks (int): Number of disjoint blocks to partition the input features. Default is 4.
      delta (int): Fixed cyclic shift constant used in each layer. Default is 1.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, n_blocks: int = 4, delta: int = 1) -> None:
        """Initialize the Uniform Block Partitioning with Fixed Cyclic Shifts feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
            n_blocks (int, optional): Number of disjoint blocks for partitioning the input vector. Default is 4.
            delta (int, optional): Fixed cyclic shift constant applied in each layer. Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.n_blocks: int = n_blocks
        self.delta: int = delta
        self.input_size: int = 80
        # Calculate block size assuming a perfect partition
        self.block_size: int = self.input_size // self.n_blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the uniform block partitioning with fixed cyclic shifts feature map.
        
        The 80-dimensional input vector is divided into n_blocks disjoint blocks. For each block (of size block_size),
        features are paired sequentially into 10 pairs. For re-uploading layer l (starting at l=1), a cyclic shift of
        shift = (delta * (l - 1)) mod block_size is applied to the pairing indices within each block. Specifically,
        for pair index i (0-indexed) in a block:
            first element index  = (2*i + shift) mod block_size
            second element index = (2*i + 1 + shift) mod block_size
        Each pair is encoded by applying a controlled-Rz rotation followed by an Ry rotation, with rotation angles
        computed as 2π times the respective feature values. The pairs from all blocks are mapped onto qubits
        in a cyclic manner. After encoding all pairs in a layer, a uniform nearest-neighbor entanglement layer is
        applied using CZ gates with periodic boundary conditions.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each feature normalized to [0.0, 1.0].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Partition the input vector into disjoint blocks
        blocks = [x[i * self.block_size : (i + 1) * self.block_size] for i in range(self.n_blocks)]

        # Repeat the encoding process for each re-uploading layer
        for rep in range(self.reps):
            layer = rep + 1  # 1-indexed layer number
            # Compute cyclic shift for this layer
            shift = (self.delta * (layer - 1)) % self.block_size
            
            global_pair_index = 0  # used to assign pairs to qubits cyclically

            # Process each block
            for block in blocks:
                # Number of pairs in the block (each pair consists of 2 features)
                num_pairs = self.block_size // 2
                
                for i in range(num_pairs):
                    # Compute indices within the block using the cyclic shift
                    first_idx = (2 * i + shift) % self.block_size
                    second_idx = (2 * i + 1 + shift) % self.block_size
                    
                    # Retrieve feature values
                    first_feature = float(block[first_idx])
                    second_feature = float(block[second_idx])
                    
                    # Compute rotation angles (scaled by 2π)
                    angle_crz = 2 * np.pi * first_feature
                    angle_ry = 2 * np.pi * second_feature
                    
                    # Map this pair onto available qubits in a cyclic manner
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits
                    
                    # Apply the encoding operations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                    
                    global_pair_index += 1
            
            # Apply uniform nearest-neighbor entanglement with periodic boundary conditions
            for j in range(self.n_qubits):
                next_qubit = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_qubit])
