import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockCyclicPairingWithConsistentNearestNeighborEntanglementFeatureMap(BaseFeatureMap):
    """Block Cyclic Pairing with Consistent Nearest-Neighbor Entanglement feature map.
    
    This feature map partitions the 80-dimensional input vector into B blocks, where B is determined by the
    number of available qubits (default B = n_qubits). In each block, the features are grouped into pairs.
    In the initial layer, each pair is statically encoded: a controlled-Rz gate rotates by an angle of 2π
    times the first feature of the pair, followed by an Ry rotation with 2π times the second feature.
    In subsequent layers, a cyclic shift is applied within each block to reconfigure the pairings dynamically.
    The cyclic shift for layer l is defined by a predetermined function k(l) which, in this implementation,
    is computed as
            shift = (((initial_shift + l - 1 - 1) mod (F - 1)) + 1),
    where F is the number of features in the block and initial_shift is a constant (default = 1).
    After encoding the pairs in all blocks, a uniform nearest-neighbor entanglement layer with periodic
    boundary conditions is applied via CZ gates to reinforce local quantum correlations.
    
    For mapping the pairs onto qubits, the total number of pairs (across all blocks) is computed and each
    pair is assigned to a control-target qubit pair in a cyclic manner:
         target_wire = (global_pair_index) mod n_qubits
         control_wire = (global_pair_index + 1) mod n_qubits
    
    Hyperparameters:
        n_qubits (int): Number of qubits in the simulator. Default is 10.
        reps (int): Number of re-uploading layers. Default is 2.
        initial_shift (int): Initial cyclic shift offset for pairing in each block. Default is 1.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, initial_shift: int = 1) -> None:
        """Initialize the Block Cyclic Pairing with Consistent Nearest-Neighbor Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
            initial_shift (int, optional): Initial shift offset for cyclic pairing. Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.initial_shift: int = initial_shift

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the block cyclic pairing feature map with uniform nearest-neighbor entanglement.
        
        The 80-dimensional input vector is first partitioned into B blocks using the number of qubits.
        For each block, the features are grouped into pairs. In the initial layer, pairs are formed as
            (first_feature, second_feature) = (block[2*j], block[2*j+1]),
        for j = 0,...,P-1, where P = floor(len(block)/2). In subsequent layers a cyclic shift is applied
        within each block to reconfigure the parings. The shift for layer l is computed as:
            shift = (((initial_shift + l - 1 - 1) % (F - 1)) + 1),
        where F is the number of features in the block.
        Each pair is then encoded by applying a controlled-Rz gate with angle 2π times the first feature,
        followed by an Ry rotation with angle 2π times the (cyclically shifted) second feature.
        The pairs (across all blocks) are mapped onto available qubits in a cyclic manner: 
            target_wire = (global_pair_index) mod n_qubits
            control_wire = (global_pair_index + 1) mod n_qubits
        Finally, a uniform nearest-neighbor entanglement layer is applied over all qubits with periodic
        boundary conditions using CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0.0, 1.0].
        """
        # Partition the input vector into blocks using np.array_split so that blocks are as equal as possible.
        blocks = np.array_split(x, self.n_qubits)
        
        # Process each layer (re-uploading cycle)
        for rep in range(self.reps):
            layer = rep + 1  # layers are 1-indexed
            global_pair_index = 0  # to assign pairs to qubits cyclically
            
            # Iterate over each block (b = 0, 1, ..., B-1) where B is self.n_qubits
            for b, block in enumerate(blocks):
                F = len(block)  # number of features in this block
                if F < 2:
                    continue  # not enough features to form a pair
                # Number of pairs in the block; use floor division (ignore any leftover feature)
                P = F // 2
                
                # Determine cyclic shift for this layer in this block.
                # Ensure shift is in the range [1, F-1] to avoid a zero offset.
                shift = ((self.initial_shift + layer - 1 - 1) % (F - 1)) + 1 if F > 1 else 1
                
                # Process each pair in the block
                for j in range(P):
                    # For static pairing in the first layer (layer=1, shift=1):
                    # first feature is at index 2*j and second is at index (2*j+1) mod F.
                    first_idx = 2 * j
                    second_idx = (2 * j + shift) % F

                    # Retrieve the corresponding features
                    first_feature = float(block[first_idx])
                    second_feature = float(block[second_idx])

                    # Compute rotation angles (scale by 2π)
                    angle_crz = 2 * np.pi * first_feature
                    angle_ry = 2 * np.pi * second_feature

                    # Map this pair onto qubits using a cyclic assignment over all pairs
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits

                    # Apply the controlled-Rz rotation and then the Ry rotation
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])

                    global_pair_index += 1
            
            # Apply a uniform nearest-neighbor entanglement layer with periodic boundary conditions
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
