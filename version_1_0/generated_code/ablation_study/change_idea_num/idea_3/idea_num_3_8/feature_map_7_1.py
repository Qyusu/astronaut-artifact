import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PreprocessedAdaptiveGlobalLocalFeatureMap(BaseFeatureMap):
    """Preprocessed Adaptive Global-Local Feature Map.

    This feature map first preprocesses the 80-dimensional input vector x by applying a fixed orthogonal
    transformation T (e.g., derived via PCA), yielding x' = T·x. The transformed vector is then partitioned into
    B disjoint blocks (default B = 4, so each block has S = 20 features). For each block b, offline analysis
    provides an adaptive cyclic shift δ_b and a block-specific scaling factor λ_b. A constant reduction factor
    α (default 0.8) is applied to moderate the rotation magnitudes. 

    Within each layer l (l = 1,...,L, with L = reps), the features in block b are paired using a cyclic
    pairing scheme. In one-indexed notation the i-th pair in block b is given by

        ( x'_{b, ((2i-1 + δ_b*(l-1)) mod S) + 1},  x'_{b, ((2i + δ_b*(l-1)) mod S) + 1} )

    which, in our 0-indexed implementation, becomes

        first_index  = ((2*i - 1 + δ_b*(l-1)) mod S)
        second_index = ((2*i + δ_b*(l-1)) mod S),   for i = 1,...,P, with P = S/2.

    Each pair is encoded by applying a controlled-Rz rotation followed by an Ry rotation with rotation angles
    computed as 2π·α·λ_b times the corresponding normalized feature values. The encoded pairs from all blocks
    are mapped onto the available qubits in a cyclic manner. 

    After the encoding in each layer, a nearest-neighbor entanglement layer (using CZ gates with periodic
    boundary conditions) is applied to reinforce local correlations. Furthermore, every second layer
    (i.e., when l mod 2 == 0) an additional global entanglement layer is applied, which entangles every
    distinct pair of qubits, thereby bridging inter-block correlations.

    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Number of encoding (re-uploading) layers, L. Default is 3.
      B            (int): Number of disjoint blocks. Default is 4.
      T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix; if None, defaults to the identity.
      alpha        (float): Reduction factor applied to rotation angles. Default is 0.8.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block. Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block. Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 3, B: int = 4, T: np.ndarray = None,
                 alpha: float = 0.8, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Preprocessed Adaptive Global-Local Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Number of encoding layers (L). Default is 3.
            B (int, optional): Number of disjoint blocks to partition the input vector. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. If not provided, uses the identity.
            alpha (float, optional): Reduction factor for rotation angles. Default is 0.8.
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
            raise ValueError("Each block must contain an even number of features to form pairs.")
        self.P = self.S // 2  # Number of pairs per block
        self.T = T if T is not None else np.eye(self.input_size)
        self.alpha = alpha
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == self.B else [1] * self.B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == self.B else [1.0] * self.B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Preprocessed Adaptive Global-Local Feature Map.

        The input vector x (of shape (80,)) is first preprocessed via the fixed orthogonal matrix T to yield
        x' = T·x. The transformed vector is then partitioned into B disjoint blocks. For each block b, and for each
        encoding layer l (l = 1,..., reps), the features are cyclically paired with shift δ_b·(l-1).
        Each pair is encoded via a controlled-Rz rotation followed by an Ry rotation, with angles given by
        2π·alpha·λ_b times the corresponding feature values. After encoding, a nearest-neighbor entanglement
        layer is applied, and every even layer (l mod 2 == 0) an additional global entanglement layer is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with features normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Preprocess input: x' = T * x
        x_prime = self.T.dot(x)

        # Partition x_prime into B disjoint blocks
        blocks = [x_prime[i * self.S : (i + 1) * self.S] for i in range(self.B)]

        # Loop over each encoding layer (l = 1, ..., reps)
        for rep in range(self.reps):
            layer = rep + 1
            global_pair_index = 0  # For cyclic mapping onto qubits

            # Process each block
            for b in range(self.B):
                block = blocks[b]
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                # Compute cyclic shift for block b in current layer
                shift = (delta_b * (layer - 1)) % self.S
                
                # For each pair in the block (i = 1, ..., P) in 1-indexed notation
                for i in range(1, self.P + 1):
                    # Convert to 0-indexed: 
                    first_idx = ((2 * i - 1 + delta_b * (layer - 1)) % self.S)  
                    second_idx = ((2 * i + delta_b * (layer - 1)) % self.S)

                    feature1 = float(block[first_idx])
                    feature2 = float(block[second_idx])

                    # Compute rotation angles scaled by alpha and lambda_b
                    angle_crz = 2 * np.pi * self.alpha * lambda_b * feature1
                    angle_ry  = 2 * np.pi * self.alpha * lambda_b * feature2

                    # Map the pair onto available qubits in a cyclic manner
                    target_wire = global_pair_index % self.n_qubits
                    control_wire = (global_pair_index + 1) % self.n_qubits

                    # Apply the encoding operations
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])

                    global_pair_index += 1
            
            # Apply local (nearest-neighbor) entanglement layer with periodic boundary conditions
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

            # Every even layer, apply an extra global entanglement layer connecting all distinct pairs of qubits
            if layer % 2 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
