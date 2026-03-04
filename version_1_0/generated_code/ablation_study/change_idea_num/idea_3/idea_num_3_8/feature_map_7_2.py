import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OrthogonalPreprocessingWithFullGlobalConnectivityFeatureMap(BaseFeatureMap):
    """Orthogonal Preprocessing with Full Global Connectivity feature map.
    
    This feature map first preprocesses the 80-dimensional input vector by applying a fixed orthogonal
    transformation T (e.g., obtained via PCA) to yield x' = T·x, which clusters correlated features.
    The transformed vector is then partitioned into B disjoint blocks. For each block b, offline computed
    adaptive cyclic shifts (δ_b) and scaling factors (λ_b) are used to modulate the encoding. In each
    layer l (l = 1, ..., L), within block b (of size S), the features are paired using a cyclic shift:

        For pair index i (with i = 1,..., P, where P = S/2):
            first_index  = ((2*i - 1 + δ_b*(l-1)) mod S)
            second_index = ((2*i     + δ_b*(l-1)) mod S)

    The corresponding rotation angles are computed as
            angle_1 = 2π · λ_b · (x' value at first_index)
            angle_2 = 2π · λ_b · (x' value at second_index)
    and the pair is encoded by a controlled-Rz rotation (with angle_1) followed by an Ry rotation (with angle_2).
    
    For mapping the encoded pairs onto qubits in a hardware-independent manner, a block-specific qubit assignment is
    used. For block b, for the i-th pair (i = 1,...,P), the target and control qubits are assigned as:
            target_wire  = (b + (i-1)*B) mod n_qubits
            control_wire = (b + (i-1)*B + 1) mod n_qubits
    
    After encoding the pairs within each block, a local nearest-neighbor entanglement (U_NN^(b)) is applied on the
    set of qubits used for that block (in cyclic order). Finally, a full global entanglement operator (U_global)
    is applied at the end of each layer, interconnecting every pair of qubits to ensure full global connectivity.
    
    Hyperparameters:
        n_qubits     (int): Number of qubits available in the simulator. Default is 10.
        reps         (int): Number of encoding (re-uploading) layers, L. Default is 3.
        B            (int): Number of disjoint blocks to partition the input vector. Default is 4.
        T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to the identity.
        delta_list   (List[int]): List of cyclic shift constants δ_b for each block. Default is [1, 1, 1, 1].
        scaling_list (List[float]): List of scaling factors λ_b for each block. Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 3, B: int = 4, T: np.ndarray = None,
                 delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Orthogonal Preprocessing with Full Global Connectivity feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of encoding layers (L). Default is 3.
            B (int, optional): Number of disjoint blocks for partitioning the input vector. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. If not provided, uses the identity.
            delta_list (List[int], optional): List of cyclic shift constants for each block. Defaults to [1]*B.
            scaling_list (List[float], optional): List of scaling factors for each block. Defaults to [1.0]*B.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.B = B
        self.input_size = 80
        if self.input_size % self.B != 0:
            raise ValueError(f"The number of blocks B must evenly divide {self.input_size}.")
        self.S = self.input_size // self.B  # Block size
        if self.S % 2 != 0:
            raise ValueError("Each block must have an even number of features to form pairs.")
        self.P = self.S // 2  # Number of pairs per block
        self.T = T if T is not None else np.eye(self.input_size)
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == self.B else [1] * self.B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == self.B else [1.0] * self.B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Orthogonal Preprocessing with Full Global Connectivity feature map.
        
        The input vector x (of shape (80,)) is first preprocessed via a fixed orthogonal transformation T,
        resulting in x' = T·x. The transformed vector is partitioned into B disjoint blocks, each of size S.
        For each block b (b = 0,..., B-1) and for each layer l (l = 1,..., reps), the features within the block
        are paired using an adaptive cyclic shift δ_b. In 0-indexed notation, for pair index i (i = 1,..., P):
            first_index  = ((2*i - 1 + δ_b*(l-1)) mod S)
            second_index = ((2*i     + δ_b*(l-1)) mod S)
        The rotation angles are computed as 2π · λ_b multiplied by the corresponding feature values.
        Each pair is encoded by applying a controlled-Rz rotation (with the first angle) followed by an Ry rotation
        (with the second angle) on qubits assigned according to:
            target_wire  = (b + (i-1)*B) mod n_qubits
            control_wire = (b + (i-1)*B + 1) mod n_qubits
        After encoding the pairs in each block, a local nearest-neighbor entanglement layer is applied on the set
        of qubits used for that block. Finally, a full global entanglement layer is applied, connecting every
        pair of qubits, before proceeding to the next layer.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with features normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Preprocess input: x' = T · x
        x_prime = self.T.dot(x)

        # Partition the preprocessed vector into B disjoint blocks
        blocks = [x_prime[i * self.S : (i + 1) * self.S] for i in range(self.B)]

        # Loop over each encoding layer (l = 1, ..., reps)
        for rep in range(self.reps):
            layer = rep + 1  # 1-indexed layer number
            # For storing the qubits used in each block for local entanglement
            block_wire_list = []
            
            # Process each block independently
            for b in range(self.B):
                current_block = blocks[b]  # a vector of length S
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                local_wires = []  # record wires used for block b in this layer
                
                # For each pair in the block (i = 1, ..., P)
                for i in range(1, self.P + 1):
                    # Compute indices within the block using cyclic shift
                    first_idx = ((2 * i - 1 + delta_b * (layer - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (layer - 1)) % self.S)
                    
                    # Retrieve the corresponding features
                    feat1 = float(current_block[first_idx])
                    feat2 = float(current_block[second_idx])
                    
                    # Compute rotation angles scaled by 2π and λ_b
                    angle_crz = 2 * np.pi * lambda_b * feat1
                    angle_ry  = 2 * np.pi * lambda_b * feat2
                    
                    # Assign qubits for this pair using a block-specific mapping
                    target_wire = (b + (i - 1) * self.B) % self.n_qubits
                    control_wire = (b + (i - 1) * self.B + 1) % self.n_qubits
                    
                    # Record the wires used for local entanglement in this block
                    local_wires.extend([target_wire, control_wire])
                    
                    # Apply the encoding operations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                
                # Determine unique qubits used in block b and apply local nearest-neighbor entanglement
                unique_wires = sorted(set(local_wires))
                block_wire_list.append(unique_wires)
                if len(unique_wires) > 1:
                    for j in range(len(unique_wires)):
                        next_j = (j + 1) % len(unique_wires)
                        qml.CZ(wires=[unique_wires[j], unique_wires[next_j]])
            
            # Apply full global entanglement: connect every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
