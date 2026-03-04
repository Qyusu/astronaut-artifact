import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PreprocessedBlockEncodingWithOptimizedScalingAndReducedGlobalFrequencyFeatureMap(BaseFeatureMap):
    """Preprocessed Block Encoding with Optimized Scaling and Reduced Global Frequency feature map.

    This feature map implements a non-trainable encoding scheme by first preprocessing the 80-dimensional
    input vector using a blended transformation, T_blend = beta * T + (1 - beta) * I. Here, T is a fixed
    orthogonal transformation (e.g., derived from PCA) that clusters correlated features, while the identity
    preserves the original features. The resulting transformed vector, x' = T_blend * x, is then partitioned
    into B disjoint blocks (default B = 4, yielding S = 20 features per block). For each block b,
    adaptive cyclic shifts (δ_b) and block-specific scaling factors (λ_b) are provided (typically computed
    offline via robust statistical calibration). A reduction factor, alpha (default 0.95), is applied to
    uniformly reduce the 2π-scaled rotation angles.

    Within each block, the features are paired in a cyclically shifted order. In layer l (l = 1, ..., L),
    for block b and for pair index i (with P = S/2 pairs per block), the pair is defined (in 1-indexed notation)
    as:

        ( x'_{b,((2i-1 + δ_b*(l-1)) mod S) + 1}, x'_{b,((2i + δ_b*(l-1)) mod S) + 1} )

    In our 0-indexed Python implementation, the pair indices in block b are computed as:

        first_index  = ((2 * i - 1 + δ_b * (l - 1)) mod S)
        second_index = ((2 * i + δ_b * (l - 1)) mod S)

    The rotation angles are then calculated as 2π * alpha * λ_b times the corresponding feature value.
    Each pair is encoded using a controlled-Rz gate (with the first angle) followed by an Ry rotation (with the
    second angle). Block-wise, qubits are assigned in a cyclic manner using a simple modulo rule: a block b is
    mapped to all qubits q satisfying (q mod B == b).

    In every encoding layer, a local nearest-neighbor entanglement is applied within each block via CZ gates
    arranged in a cyclic (periodic) pattern. Additionally, a terminal global entanglement layer is applied
    every fourth layer (i.e., when l modulo 4 equals 0) to interconnect qubits across blocks, thereby
    capturing inter-block correlations without over-entangling the circuit.

    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Total number of encoding layers L. Must be at least 2. Default is 4.
      B            (int): Number of disjoint blocks for partitioning the input vector. Default is 4.
      T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to the identity.
      beta         (float): Blending parameter in [0, 1] for T_blend. Default is 0.5.
      alpha        (float): Reduction factor for rotation angles (should be < 1). Default is 0.95.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block. Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block. Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 4, B: int = 4, T: np.ndarray = None, beta: float = 0.5,
                 alpha: float = 0.95, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Preprocessed Block Encoding with Optimized Scaling and Reduced Global Frequency feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Total number of encoding layers L (>= 2). Default is 4.
            B (int, optional): Number of disjoint blocks for partitioning the input vector. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. If not provided, defaults to identity.
            beta (float, optional): Blending parameter for the transformation. Default is 0.5.
            alpha (float, optional): Reduction factor for rotation angles. Default is 0.95.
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
            raise ValueError("Each block must contain an even number of features to form pairs.")
        self.P = self.S // 2  # Number of pairs per block
        self.T = T if T is not None else np.eye(self.input_size)
        self.beta = beta
        self.T_blend = self.beta * self.T + (1 - self.beta) * np.eye(self.input_size)
        self.alpha = alpha
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == B else [1] * B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == B else [1.0] * B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Preprocessed Block Encoding with Optimized Scaling and Reduced Global Frequency feature map.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")
        
        # Step 1: Preprocess the input using the blended transformation T_blend
        x_prime = self.T_blend.dot(x)
        
        # Step 2: Partition the transformed vector into B disjoint blocks
        blocks = [x_prime[i * self.S : (i + 1) * self.S] for i in range(self.B)]
        
        # Helper function: Return list of qubits assigned to block b (those qubits q for which q mod B == b)
        def get_block_qubits(b: int) -> list:
            return [q for q in range(self.n_qubits) if q % self.B == b]
        
        # Loop over each encoding layer, l = 1, ..., reps
        for l in range(1, self.reps + 1):
            # For each block b (b = 0, 1, ..., B-1)
            for b in range(self.B):
                block = blocks[b]  # A vector of length S
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                block_qubits = get_block_qubits(b)
                num_qubits_block = len(block_qubits)
                # For each pair in the block (i = 1, ..., P in 1-indexed notation)
                for i in range(1, self.P + 1):
                    # Compute 0-indexed pair indices with cyclic shift based on layer l
                    first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                    feature1 = float(block[first_idx])
                    feature2 = float(block[second_idx])
                    # Compute rotation angles scaled by 2π, alpha, and lambda_b
                    angle_crz = 2 * np.pi * self.alpha * lambda_b * feature1
                    angle_ry  = 2 * np.pi * self.alpha * lambda_b * feature2
                    # Map the i-th pair within block b to qubits in a cyclic manner
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                
                # Apply local nearest-neighbor entanglement within block b (cyclic connectivity)
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        qml.CZ(wires=[block_qubits[j], block_qubits[(j + 1) % num_qubits_block]])
            
            # Global entanglement layer: apply every fourth layer (i.e., when l mod 4 == 0)
            if l % 4 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
