import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedBlendedPreprocessingWithMildGlobalCouplingFeatureMap(BaseFeatureMap):
    """Optimized Blended Preprocessing with Mild Global Coupling feature map.

    This feature map encodes an 80-dimensional input vector using a fixed, non-trainable linear transformation
    that both reorders and preserves the feature dynamics. First, the input is transformed by the blended
    operation

        T_blend = beta * T + (1 - beta) * I,

    where T is a fixed orthogonal matrix (e.g. obtained via PCA) and I is the identity. This blending preserves
    the complete dynamic range of the data. The transformed vector

        x' = T_blend * x

    is then partitioned into B disjoint blocks (with block size S = 80/B). For each block b, predetermined cyclic
    shift parameters (δ_b) and scaling factors (λ_b) (computed offline using robust statistical techniques) modulate
    the encoding. In each encoding layer l (l = 1, …, L), within each block the features are paired in a cyclic
    manner. For the i-th pair (i = 1, …, P with P = S/2) in block b, the pair indices (in 0-indexed form) are computed as:

        first_index  = ((2 * i - 1 + δ_b * (l - 1)) mod S)
        second_index = ((2 * i + δ_b * (l - 1)) mod S)

    Each pair is encoded by applying a controlled-Rz rotation followed by an Ry rotation with rotation angles

        angle_CRZ = 2π * α * λ_b * (x' value at first_index)
        angle_RY  = 2π * α * λ_b * (x' value at second_index)

    where the reduction factor α is fixed (default 0.95). Block-specific qubits are assigned by mapping block b to the
    set of qubits satisfying q mod B == b. Within each block, local (nearest-neighbor) entanglement is applied via
    CZ gates arranged in cyclic order. In addition, every third encoding layer (i.e., when l mod 3 == 0) a mild
    global entanglement operator (U_global_soft) is applied, which is implemented by applying CZ gates between every
    pair of qubits to softly couple inter-block features.

    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Total number of encoding layers L. Default is 4.
      B            (int): Number of disjoint blocks for partitioning the input vector. Default is 4.
      T            (np.ndarray): An 80x80 fixed orthogonal transformation matrix. If None, defaults to the identity.
      beta         (float): Blending parameter for T_blend, in [0, 1]. Default is 0.5.
      alpha        (float): Reduction factor for rotation angles. Default is 0.95.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block (length B). Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block (length B). Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 4, B: int = 4, T: np.ndarray = None, beta: float = 0.5,
                 alpha: float = 0.95, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Optimized Blended Preprocessing with Mild Global Coupling feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits available in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers L. Default is 4.
            B (int, optional): Number of disjoint blocks. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. Defaults to identity if None.
            beta (float, optional): Blending parameter for T_blend. Default is 0.5.
            alpha (float, optional): Reduction factor for rotation angles. Default is 0.95.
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
        self.beta = beta
        self.T_blend = self.beta * self.T + (1 - self.beta) * np.eye(self.input_size)
        self.alpha = alpha
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == B else [1] * B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == B else [1.0] * B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")
        
        # Apply blended transformation: x' = T_blend * x
        x_prime = self.T_blend.dot(x)
        
        # Partition x_prime into B disjoint blocks (each of length S)
        blocks = [x_prime[i * self.S:(i + 1) * self.S] for i in range(self.B)]
        
        # Loop over encoding layers l = 1, ..., reps
        for l in range(1, self.reps + 1):
            # For each block b, perform block-wise encoding and local entanglement
            for b in range(self.B):
                block = blocks[b]  # block is a vector of length S
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                # Assign qubits to block b: here, we choose qubits with indices satisfying q mod B == b
                block_qubits = [q for q in range(self.n_qubits) if q % self.B == b]
                num_qubits_block = len(block_qubits)
                # Encode each pair in block b (i = 1,..., P, using 1-indexing)
                for i in range(1, self.P + 1):
                    # Calculate 0-indexed feature indices with cyclic shift:
                    first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                    feature1 = float(block[first_idx])
                    feature2 = float(block[second_idx])
                    angle_crz = 2 * np.pi * self.alpha * lambda_b * feature1
                    angle_ry  = 2 * np.pi * self.alpha * lambda_b * feature2
                    # Map the i-th pair to qubits in a cyclic manner within block b
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                
                # Apply nearest-neighbor (local) entanglement within block b (cyclic connectivity)
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        next_wire = block_qubits[(j + 1) % num_qubits_block]
                        qml.CZ(wires=[block_qubits[j], next_wire])
            
            # Every third layer, apply a mild global entanglement operator (U_global_soft) to couple all qubits
            if l % 3 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
