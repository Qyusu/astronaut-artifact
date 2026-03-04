import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveBlendedPreprocessingWithFrequentGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Blended Preprocessing with Frequent Global Entanglement feature map.

    This feature map first preprocesses an 80-dimensional input vector by applying a blended transformation
    T_blend = beta * T + (1 - beta) * I, where T is a fixed orthogonal transformation (e.g., obtained via PCA)
    and I is the identity. This operation reorders correlated features while preserving individual feature
    characteristics. The transformed vector is then normalized to ensure uniform scaling. Next, the normalized
    vector \(\hat{x}\) is partitioned into B disjoint blocks (default B = 4, so each block has S = 20 features).
    For each block b, adaptive cyclic shift parameters (δ_b) and scaling factors (λ_b) (computed offline via robust
    statistical methods) are used. In each layer l (l = 1,..., L), the features in block b are paired in a cyclic
    manner. For the i-th pair (with 1 ≤ i ≤ P, where P = S/2) in block b, using 0-index notation the indices are computed as:

        first_index  = ((2 * i - 1 + δ_b * (l - 1)) mod S) 
        second_index = ((2 * i     + δ_b * (l - 1)) mod S)

    The rotation angles are given by

        angle = 2π * α * λ_b * \(\hat{x}\)_{b, index}

    with a fixed reduction factor α (default 0.8). Each pair is encoded by applying a controlled-Rz rotation (with the
    first angle) followed by an Ry rotation (with the second angle). Within each block, a local nearest-neighbor
    entanglement operator is applied (using CZ gates in cyclic order). Moreover, every even layer (i.e., when l mod 2 == 0)
    a global entanglement operator (here implemented as full connectivity using CZ gates) is interleaved to couple qubits
    across blocks, ensuring robust inter-block correlations.

    The overall circuit is therefore a product over L layers of the block-wise encoding and entanglement operations.

    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Number of encoding layers L. Default is 4.
      B            (int): Number of disjoint blocks for partitioning the input vector. Default is 4.
      T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to the identity.
      beta         (float): Blending parameter for T_blend, in [0, 1]. Default is 0.5.
      alpha        (float): Reduction factor for rotation angles. Default is 0.8.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block (length B). Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block (length B). Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 4, B: int = 4, T: np.ndarray = None, beta: float = 0.5,
                 alpha: float = 0.8, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Adaptive Blended Preprocessing with Frequent Global Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of encoding layers L. Default is 4.
            B (int, optional): Number of disjoint blocks. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. If not provided, uses identity.
            beta (float, optional): Blending parameter for the transformation. Default is 0.5.
            alpha (float, optional): Reduction factor for rotation angles. Default is 0.8.
            delta_list (List[int], optional): List of cyclic shift constants (length B). Defaults to [1]*B.
            scaling_list (List[float], optional): List of scaling factors (length B). Defaults to [1.0]*B.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.B = B
        self.input_size = 80
        if self.input_size % self.B != 0:
            raise ValueError(f"Number of blocks B must evenly divide {self.input_size}.")
        self.S = self.input_size // self.B  # Block size
        if self.S % 2 != 0:
            raise ValueError("Each block must have an even number of features to form pairs.")
        self.P = self.S // 2  # Number of pairs per block
        self.T = T if T is not None else np.eye(self.input_size)
        self.beta = beta
        self.T_blend = self.beta * self.T + (1 - self.beta) * np.eye(self.input_size)
        self.alpha = alpha
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == self.B else [1] * self.B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == self.B else [1.0] * self.B

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        """Normalize a vector using min-max scaling to [0, 1]."""
        min_val = np.min(vec)
        max_val = np.max(vec)
        if max_val - min_val < 1e-8:
            return vec
        return (vec - min_val) / (max_val - min_val)

    def _get_block_qubits(self, b: int) -> list:
        """Get the list of qubits assigned to block b. Here, we assign qubits such that q mod B == b."""
        return [q for q in range(self.n_qubits) if q % self.B == b]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Blended Preprocessing with Frequent Global Entanglement feature map.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each component typically normalized.
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Step 1: Blended transformation: x' = T_blend * x
        x_prime = self.T_blend.dot(x)

        # Step 2: Normalize the transformed vector
        x_hat = self._normalize(x_prime)

        # Step 3: Partition x_hat into B disjoint blocks (each of length S)
        blocks = [x_hat[i * self.S:(i + 1) * self.S] for i in range(self.B)]

        # Loop over each encoding layer l = 1, ..., reps
        for l in range(1, self.reps + 1):
            # For each block b
            for b in range(self.B):
                block = blocks[b]  # a vector of length S
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                block_qubits = self._get_block_qubits(b)
                num_qubits_block = len(block_qubits)
                # For each pair in block b, i = 1, ..., P (using 1-indexing)
                for i in range(1, self.P + 1):
                    # Compute pair indices in 0-indexed notation using cyclic shift
                    first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                    feature1 = float(block[first_idx])
                    feature2 = float(block[second_idx])
                    angle_crz = 2 * np.pi * self.alpha * lambda_b * feature1
                    angle_ry = 2 * np.pi * self.alpha * lambda_b * feature2
                    # Map the i-th pair to qubits in a cyclic manner within block b
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                
                # Apply local nearest-neighbor entanglement within block b (cyclic connectivity)
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        qml.CZ(wires=[block_qubits[j], block_qubits[(j + 1) % num_qubits_block]])
            
            # Every even layer, apply a global entanglement operator (U_global_soft)
            if l % 2 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
