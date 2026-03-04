import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveBlockSpecificCyclicShiftsWithUniformNearestNeighborEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Block-Specific Cyclic Shifts with Uniform Nearest-Neighbor Entanglement feature map.

    This feature map divides the 80-dimensional normalized input vector into B disjoint blocks (default B = n_qubits).
    For each block b, an offline-determined cyclic shift (δ_b) and a block-specific scaling factor (λ_b) are used
    to adaptively encode the features within that block. The block is assumed to have S features (its block size).
    Within block b, the features are paired such that for the i-th pair (i = 1, ..., P where P = floor(S/2)):

        - The first element is selected as the feature at index: ((2*i - 1 + δ_b) mod S)   [0-indexed]
        - The second element is selected as the feature at index: ((2*i + δ_b) mod S)       [0-indexed]

    Each pair is then encoded via a controlled-Rz gate with a rotation angle of 2π·λ_b times the first feature's value,
    followed by an Ry rotation with 2π·λ_b times the second feature's value. After encoding all pairs from every block
    in a given layer, a uniform nearest-neighbor entanglement layer is applied using CZ gates with periodic boundary
    conditions, ensuring robust local quantum correlations. This process is repeated for a specified number of layers.

    Hyperparameters:
      n_qubits (int): Number of qubits available in the simulator (default: 10).
      reps (int): Number of re-uploading layers (default: 2).
      n_blocks (int): Number of blocks to partition the input features (default: 10).
      delta_list (List[int]): List of cyclic shift values δ_b for each block b. If not provided, defaults to [1]*n_blocks.
      scaling_list (List[float]): List of scaling factors λ_b for each block b. If not provided, defaults to [1.0]*n_blocks.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, n_blocks: int = 10, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Adaptive Block-Specific Cyclic Shifts with Uniform Nearest-Neighbor Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of re-uploading layers. Default is 2.
            n_blocks (int, optional): Number of blocks to partition the input. Default is 10.
            delta_list (List[int], optional): List of cyclic shift values for each block. Default is None, which sets [1]*n_blocks.
            scaling_list (List[float], optional): List of scaling factors for each block. Default is None, which sets [1.0]*n_blocks.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.n_blocks = n_blocks
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == n_blocks else [1] * n_blocks
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == n_blocks else [1.0] * n_blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the adaptive block-specific cyclic shift feature map with uniform nearest-neighbor entanglement.

        The 80-dimensional input vector is partitioned into n_blocks disjoint blocks. For each block b, the block size S is determined
        and the features are paired. For the i-th pair in block b (with i = 1, ..., floor(S/2)):
            first index  = ((2*i - 1 + δ_b) mod S)
            second index = ((2*i + δ_b) mod S)
        where δ_b (delta_list[b]) is the cyclic shift for block b. The encoding uses a block-specific scaling factor λ_b (scaling_list[b])
        such that the rotation angles are computed as 2π * λ_b * feature_value.

        Each pair is mapped onto available qubits in a cyclic manner:
            target_wire = (global_pair_index) mod n_qubits
            control_wire = (global_pair_index + 1) mod n_qubits
        After encoding all pairs from every block in the layer, a uniform nearest-neighbor entanglement layer is applied using CZ gates
        with periodic boundary conditions.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized in [0.0, 1.0].
        """
        # Partition the input vector into n_blocks blocks as evenly as possible
        blocks = np.array_split(x, self.n_blocks)

        # Repeat the encoding process over the specified number of layers
        for rep in range(self.reps):
            global_pair_index = 0  # used to assign pairs to qubits cyclically across all blocks
            
            # Process each block
            for b, block in enumerate(blocks):
                S = len(block)  # number of features in the block
                if S < 2:
                    continue  # Skip blocks that are too small to form a pair
                P = S // 2  # number of pairs in this block
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                
                # For each pair in the block (i from 1 to P)
                for i in range(1, P + 1):
                    # Compute 0-indexed feature indices for the pair using cyclic pairing with shift delta_b
                    first_idx = ((2 * i - 1 + delta_b) % S)
                    second_idx = ((2 * i + delta_b) % S)
                    
                    first_feature = float(block[first_idx])
                    second_feature = float(block[second_idx])
                    
                    # Calculate rotation angles scaled by the block-specific factor lambda_b
                    angle_crz = 2 * np.pi * lambda_b * first_feature
                    angle_ry  = 2 * np.pi * lambda_b * second_feature
                    
                    # Map the pair onto qubits in a cyclic manner
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits
                    
                    # Apply the controlled-Rz rotation (with control_wire controlling target_wire)
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    # Apply the Ry rotation on the target qubit
                    qml.RY(phi=angle_ry, wires=[target_wire])
                    
                    global_pair_index += 1
            
            # Apply a uniform nearest-neighbor entanglement layer with periodic boundary conditions
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
