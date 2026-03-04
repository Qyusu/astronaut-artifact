import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PreprocessedBlockEncodingWithReducedScalingAndTerminalGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Preprocessed Block Encoding with Reduced Scaling and Terminal Global Entanglement feature map.

    This feature map implements a non-trainable quantum kernel based on a fixed orthogonal preprocessing
    and block-wise encoding with reduced scaling. The 80-dimensional input vector x (with features normalized
    to [0, 1]) is first preprocessed by a fixed orthogonal transformation T to yield x' = T·x, which clusters
    correlated features. The transformed vector is partitioned into B disjoint blocks (default B = 4, so each block
    contains S = 20 features). For each block b, adaptive cyclic shifts (δ_b) and scaling factors (λ_b) are set
    (typically determined offline via optimization methods) and then uniformly reduced by a constant factor α
    (with α < 1, default α = 0.8) to mitigate excessive rotations and phase wrapping.

    Within each block, the features are paired in a cyclically shifted order. In a given encoding layer l (with
    l = 1, ..., L), for block b the i-th pair (with i = 1,..., P, where P = S/2) is defined (in 0-indexed notation)
    as follows:
      
        first_index  = ((2*i - 1 + δ_b * (l-1)) mod S)
        second_index = ((2*i     + δ_b * (l-1)) mod S)
      
    The rotation angles are computed as 2π · α · λ_b multiplied by the feature values at these indices.
    Each pair is encoded by applying a controlled-Rz rotation (using the first angle) followed by an Ry rotation
    (using the second angle). The operations for each block are mapped onto a predetermined subset of qubits
    (assigned via a simple modulo scheme based on the block index) and are followed by a local nearest-neighbor
    entanglement layer (using CZ gates) within each block.

    The overall circuit is built in two stages:
      1. For the first L-1 layers, block-wise local encoding and entanglement are applied.
      2. A terminal global entanglement layer (U_global) is then applied to entangle all qubits, followed by a
         final block-wise encoding (with local entanglement) on the last layer.

    Hyperparameters:
      n_qubits     (int): Number of qubits available in the simulator. Default is 10.
      reps         (int): Total number of encoding layers L. Must be at least 2. Default is 3.
      B            (int): Number of disjoint blocks to partition the input vector. Default is 4.
      T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to the identity.
      alpha        (float): Reduction factor applied to the rotation angles. Default is 0.8.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block b. Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block b. Default is [1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, reps: int = 3, B: int = 4, T: np.ndarray = None,
                 alpha: float = 0.8, delta_list: list = None, scaling_list: list = None) -> None:
        """Initialize the Preprocessed Block Encoding with Reduced Scaling and Terminal Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            reps (int, optional): Total number of encoding layers L (must be >= 2). Default is 3.
            B (int, optional): Number of disjoint blocks to partition the input vector. Default is 4.
            T (np.ndarray, optional): An 80x80 fixed orthogonal transformation matrix. If not provided, defaults to the identity.
            alpha (float, optional): Reduction factor for rotation angles. Default is 0.8.
            delta_list (List[int], optional): List of cyclic shift constants for each block. Defaults to [1]*B.
            scaling_list (List[float], optional): List of scaling factors for each block. Defaults to [1.0]*B.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if reps < 2:
            raise ValueError("Number of layers (reps) must be at least 2 for this feature map.")
        self.n_qubits = n_qubits
        self.reps = reps
        self.B = B
        self.input_size = 80
        if self.input_size % self.B != 0:
            raise ValueError(f"The number of blocks B ({B}) must evenly divide {self.input_size}.")
        self.S = self.input_size // self.B  # Block size, e.g., 20 if B=4
        if self.S % 2 != 0:
            raise ValueError("Each block must have an even number of features to form pairs.")
        self.P = self.S // 2  # Number of pairs per block, e.g., 10
        self.T = T if T is not None else np.eye(self.input_size)
        self.alpha = alpha
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == B else [1] * B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == B else [1.0] * B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Preprocessed Block Encoding with Reduced Scaling
        and Terminal Global Entanglement feature map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each feature normalized to [0, 1].
        """
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")

        # Step 1: Preprocess the input using the fixed orthogonal transformation T
        x_prime = self.T.dot(x)

        # Step 2: Partition the transformed vector into B disjoint blocks
        blocks = [x_prime[i * self.S: (i + 1) * self.S] for i in range(self.B)]

        # Define a helper function to get qubit assignments for a given block b
        def get_block_qubits(b):
            # Assign qubits based on block index: use qubits q such that q mod B == b
            return [q for q in range(self.n_qubits) if q % self.B == b]

        # Step 3: Apply the first (reps - 1) layers of block-wise encoding with local (nearest-neighbor) entanglement
        for l in range(1, self.reps):  # layers 1 to reps-1
            # For each block b
            for b in range(self.B):
                block = blocks[b]
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                # Calculate effective shift for this layer in block b
                shift_val = delta_b * (l - 1)
                # Get the qubits assigned to block b
                block_qubits = get_block_qubits(b)
                num_qubits_block = len(block_qubits)

                # For each pair in this block (i = 1,..., P in 1-indexed notation)
                for i in range(1, self.P + 1):
                    # Compute pair indices in 0-indexed notation
                    first_idx = ((2 * i - 1 + shift_val) % self.S)
                    second_idx = ((2 * i + shift_val) % self.S)

                    # Compute rotation angles scaled by 2π, alpha, and lambda_b
                    angle_crz = 2 * np.pi * self.alpha * lambda_b * float(block[first_idx])
                    angle_ry  = 2 * np.pi * self.alpha * lambda_b * float(block[second_idx])

                    # Map the i-th pair in block b to qubits in a cyclic manner
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]

                    # Apply the encoding: controlled-Rz and then Ry
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])

                # Apply local nearest-neighbor entanglement within block b
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        q1 = block_qubits[j]
                        q2 = block_qubits[(j + 1) % num_qubits_block]
                        qml.CZ(wires=[q1, q2])

        # Step 4: Apply a terminal global entanglement layer (U_global) across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Step 5: Apply the final (terminal) encoding layer (l = reps) with local encoding and entanglement
        l = self.reps
        for b in range(self.B):
            block = blocks[b]
            delta_b = self.delta_list[b]
            lambda_b = self.scaling_list[b]
            shift_val = delta_b * (l - 1)
            block_qubits = get_block_qubits(b)
            num_qubits_block = len(block_qubits)
            for i in range(1, self.P + 1):
                first_idx = ((2 * i - 1 + shift_val) % self.S)
                second_idx = ((2 * i + shift_val) % self.S)
                angle_crz = 2 * np.pi * self.alpha * lambda_b * float(block[first_idx])
                angle_ry  = 2 * np.pi * self.alpha * lambda_b * float(block[second_idx])
                r = (i - 1) % num_qubits_block
                target_wire = block_qubits[r]
                control_wire = block_qubits[(r + 1) % num_qubits_block]
                qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                qml.RY(phi=angle_ry, wires=[target_wire])
            if num_qubits_block > 1:
                for j in range(num_qubits_block):
                    q1 = block_qubits[j]
                    q2 = block_qubits[(j + 1) % num_qubits_block]
                    qml.CZ(wires=[q1, q2])
