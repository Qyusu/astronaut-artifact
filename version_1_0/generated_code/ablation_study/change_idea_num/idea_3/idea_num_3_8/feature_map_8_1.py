import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PreprocessedBlockEncodingWithReducedScalingAndTerminalGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Preprocessed Block Encoding with Reduced Scaling and Terminal Global Entanglement feature map.
    
    This feature map implements a non-trainable quantum kernel that first preprocesses the 80-dimensional
    input vector using a fixed orthogonal transformation T (i.e., x' = T·x). The transformed vector is
    then partitioned into B disjoint blocks. For each block b, offline computed adaptive cyclic shifts (δ_b)
    and scaling factors (λ_b) are applied, and the rotation angles are uniformly reduced by a constant factor
    α (< 1) to mitigate phase wrapping. Within each block, features are paired in a cyclic manner and encoded
    via a controlled-Rz rotation followed by an Ry rotation, with angles given by 2π·α·λ_b times the
    normalized feature values. Local nearest-neighbor entanglement (U_NN^(b)) is applied separately within each block
    at every encoding layer, and after L-1 layers a full global entanglement operator (U_global) is applied
    to interconnect all qubits. Finally, a terminal block encoding layer is applied.
    
    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Total number of encoding layers L (must be >= 2). Default is 3.
      B            (int): Number of disjoint blocks for partitioning the input vector. Default is 4.
      T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to the identity.
      alpha        (float): Reduction factor applied to rotation angles. Default is 0.8.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block. Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block. Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 3, B: int = 4, T: np.ndarray = None,
                 alpha: float = 0.8, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Preprocessed Block Encoding with Reduced Scaling and Terminal Global Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Total number of encoding layers L (must be >= 2). Default is 3.
            B (int, optional): Number of disjoint blocks to partition the input vector. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. If not provided, defaults to identity.
            alpha (float, optional): Reduction factor for rotation angles (< 1). Default is 0.8.
            delta_list (List[int], optional): List of cyclic shift constants for each block. Defaults to [1]*B.
            scaling_list (List[float], optional): List of scaling factors for each block. Defaults to [1.0]*B.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if reps < 2:
            raise ValueError("Number of encoding layers (reps) must be at least 2.")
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
        self.alpha = alpha
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == B else [1] * B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == B else [1.0] * B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Preprocessed Block Encoding with Reduced Scaling and
        Terminal Global Entanglement feature map.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")
        
        # Step 1: Preprocess the input using the fixed orthogonal transformation T
        x_prime = self.T.dot(x)
        
        # Step 2: Partition the preprocessed vector into B disjoint blocks
        blocks = [x_prime[i * self.S : (i + 1) * self.S] for i in range(self.B)]
        
        # Helper function: returns list of qubits assigned to block b.
        def get_block_qubits(b: int) -> list:
            return [q for q in range(self.n_qubits) if q % self.B == b]
        
        # Step 3: Apply the first (reps - 1) encoding layers with block-wise local encoding and entanglement
        for l in range(1, self.reps):  # Layers 1 to reps-1
            # For each block b
            for b in range(self.B):
                current_block = blocks[b]  # a vector of length S
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                block_qubits = get_block_qubits(b)
                num_qubits_block = len(block_qubits)
                # For each pair in the block (i = 1,..., P) in 1-indexed notation
                for i in range(1, self.P + 1):
                    # Compute 0-indexed pair indices using cyclic shift
                    first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                    
                    # Compute rotation angles: 2π * alpha * lambda_b * (feature value)
                    angle_crz = 2 * np.pi * self.alpha * lambda_b * float(current_block[first_idx])
                    angle_ry  = 2 * np.pi * self.alpha * lambda_b * float(current_block[second_idx])
                    
                    # Map the i-th pair to qubits in a cyclic manner within the block
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]
                    
                    # Apply the encoding operations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                
                # Apply local nearest-neighbor entanglement within block b (cyclic order)
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        qml.CZ(wires=[block_qubits[j], block_qubits[(j + 1) % num_qubits_block]])
        
        # Step 4: Apply a terminal global entanglement layer across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 5: Apply the final (terminal) encoding layer (l = reps) with block-wise local encoding
        l = self.reps
        for b in range(self.B):
            current_block = blocks[b]
            delta_b = self.delta_list[b]
            lambda_b = self.scaling_list[b]
            block_qubits = get_block_qubits(b)
            num_qubits_block = len(block_qubits)
            for i in range(1, self.P + 1):
                first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                angle_crz = 2 * np.pi * self.alpha * lambda_b * float(current_block[first_idx])
                angle_ry  = 2 * np.pi * self.alpha * lambda_b * float(current_block[second_idx])
                r = (i - 1) % num_qubits_block
                target_wire = block_qubits[r]
                control_wire = block_qubits[(r + 1) % num_qubits_block]
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                qml.RY(phi=angle_ry, wires=[target_wire])
            if num_qubits_block > 1:
                for j in range(num_qubits_block):
                    qml.CZ(wires=[block_qubits[j], block_qubits[(j + 1) % num_qubits_block]])
