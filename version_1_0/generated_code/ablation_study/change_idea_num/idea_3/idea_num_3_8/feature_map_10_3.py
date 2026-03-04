import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedBlendedBlockEncodingWithIncreasedRotationSensitivityFeatureMap(BaseFeatureMap):
    """Simplified Blended Block Encoding with Increased Rotation Sensitivity feature map.
    
    This feature map applies a blended transformation to the input vector without further normalization,
    thereby preserving the full dynamic range. The transformation is defined as:

        T_blend = beta * T + (1 - beta) * I

    where T is a fixed orthogonal matrix and I is the identity. The transformed input x' = T_blend * x
    is then partitioned into B disjoint blocks (with block size S = 80/B). For each block b, offline-computed
    cyclic shift parameters (δ_b) and scaling factors (λ_b) modulate the encoding. Within each block, features
    are paired sequentially and encoded via a controlled-Rz rotation followed by an Ry rotation, with rotation
    angles computed as:

        angle_CRZ = 2π * λ_b * (feature value)
        angle_RY  = 2π * λ_b * (feature value)

    (An implicit reduction factor α of 1.0 is used to maximize sensitivity.)
    Qubits are assigned to blocks by mapping block b to those qubits q for which q mod B == b.
    A local nearest-neighbor entanglement is applied within each block at every layer, and a full global
    entanglement layer is inserted every third layer to capture inter-block correlations.
    
    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Number of encoding layers L. Default is 4.
      B            (int): Number of disjoint blocks. Default is 4.
      T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to the identity.
      beta         (float): Blending parameter for T_blend, in [0, 1]. Default is 0.5.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block (length B). Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block (length B). Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 4, B: int = 4, T: np.ndarray = None, beta: float = 0.5,
                 delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Simplified Blended Block Encoding with Increased Rotation Sensitivity feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers L. Default is 4.
            B (int, optional): Number of disjoint blocks to partition the input vector. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. Defaults to identity if None.
            beta (float, optional): Blending parameter for the transformation. Default is 0.5.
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
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == B else [1] * B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == B else [1.0] * B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Blended Block Encoding with Increased Rotation Sensitivity feature map.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element typically normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Apply the blended transformation: x' = T_blend * x
        x_prime = self.T_blend.dot(x)
        
        # Partition x_prime into B disjoint blocks (each of length S)
        blocks = [x_prime[i * self.S : (i + 1) * self.S] for i in range(self.B)]
        
        # Loop over encoding layers l = 1, ..., reps
        for l in range(1, self.reps + 1):
            # Process each block b
            for b in range(self.B):
                block = blocks[b]  # Block is a vector of length S
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                # Assign qubits to block b: choose those qubits q for which q mod B == b
                block_qubits = [q for q in range(self.n_qubits) if q % self.B == b]
                num_qubits_block = len(block_qubits)
                # For each pair i = 1, ..., P (using 1-indexing)
                for i in range(1, self.P + 1):
                    # Compute 0-indexed indices with cyclic shift based on layer l
                    first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                    feature1 = float(block[first_idx])
                    feature2 = float(block[second_idx])
                    # Compute rotation angles: 2π * λ_b * (feature value); here alpha is implicitly 1.0
                    angle_crz = 2 * np.pi * lambda_b * feature1
                    angle_ry = 2 * np.pi * lambda_b * feature2
                    # Map the i-th pair to qubits in a cyclic manner within the block
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                
                # Apply local nearest-neighbor entanglement within block b (cyclic connectivity)
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        qml.CZ(wires=[block_qubits[j], block_qubits[(j + 1) % num_qubits_block]])
            
            # Every third layer, apply a full global entanglement layer connecting all qubits
            if l % 3 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
