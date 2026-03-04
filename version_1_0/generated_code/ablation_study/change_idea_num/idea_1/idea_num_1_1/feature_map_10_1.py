import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StratifiedAdaptiveGlobalStarFeatureMap(BaseFeatureMap):
    """Stratified Adaptive Global Star Feature Map.

    This feature map reorganizes the 80 PCA-reduced features using a stratified sampling scheme rather than an aggressive cyclic permutation.
    The features are divided into 4 blocks so that each block receives a balanced mix from different segments of the PCA order.
    For example, Block 1 is formed by taking features 1–5, 21–25, 41–45, and 61–65 (using 1-indexed notation).
    In each block, the 10 qubits are uniformly encoded using an Rz-Ry rotation sequence, where the rotation angles are
    computed as 2π multiplied by the respective feature value and an adaptive scaling factor λ_k. The adaptive scaling
    factor for block k is defined as:
        λ_k = λ * (V_k / ḠV),
    where V_k is the variance of block k and ḠV is the average variance across all blocks, with λ being a predetermined
    hyperparameter. After encoding each block, a local star entanglement layer is applied via controlled-Z (CZ) gates from
    a designated central qubit (qubit 0) to all other qubits. Finally, a global star entanglement layer is applied across all
    qubits to integrate inter-block information.

    The overall unitary transformation is given by:
        U(x) = E_global * (U_1(x) U_2(x) U_3(x) U_4(x)),
    where each U_k(x) represents the encoding and local entanglement for block k and
    E_global is the global star entanglement layer.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 4, lambda_val: float = 1.0) -> None:
        """Initialize the Stratified Adaptive Global Star Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the 80-dimensional input into. Default is 4.
            lambda_val (float, optional): Predetermined hyperparameter (λ) for adaptive scaling. The adaptive scaling factor
                                          for each block k is computed as λ_k = λ * (V_k / ḠV), where V_k is the variance of block k
                                          and ḠV is the average variance across blocks. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.lambda_val = lambda_val

        # Precompute stratified block indices for an 80-dimensional input.
        # The stratification is performed by dividing the 80 features into 4 blocks, each containing 4
        # segments of 5 consecutive features. For example:
        #   Block 1: x[0:5], x[20:25], x[40:45], x[60:65]
        #   Block 2: x[5:10], x[25:30], x[45:50], x[65:70]
        #   Block 3: x[10:15], x[30:35], x[50:55], x[70:75]
        #   Block 4: x[15:20], x[35:40], x[55:60], x[75:80]
        self.block_indices = []
        for block in range(n_blocks):
            indices = []
            for seg in range(4):
                start = 20 * seg + 5 * block
                indices.extend(range(start, start + 5))
            self.block_indices.append(np.array(indices))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Stratified Adaptive Global Star Feature Map.

        The 80-dimensional input vector x is re-organized via a stratified sampling scheme into 4 blocks.
        For example, Block 1 consists of features x[0:5], x[20:25], x[40:45], and x[60:65].
        For each block k, the following steps are performed:
          1. Compute the adaptive scaling factor:
                 λ_k = lambda_val * (V_k / ḠV),
             where V_k is the variance of the block and ḠV is the average variance across all blocks.
          2. For each qubit j (j = 0,...,9), apply:
                 Rz(2π * λ_k * f_{k,2j}) followed by
                 Ry(2π * λ_k * f_{k,2j+1}),
             where f_{k,i} are the features in block k.
          3. Apply a local star entanglement layer using CZ gates from the central qubit (qubit 0) to all other qubits.
        After processing all blocks, a final global star entanglement layer is applied across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        block_variances = []
        block_features_list = []

        # Compute block features and their variances
        for k in range(self.n_blocks):
            indices = self.block_indices[k]
            block_features = x[indices]  # a vector of 20 features for block k
            block_features_list.append(block_features)
            V_k = np.var(block_features)
            block_variances.append(V_k)

        # Compute average variance across blocks
        V_bar = np.mean(block_variances)
        if V_bar < 1e-10:
            V_bar = 1.0  # Avoid division by zero

        # Process each block sequentially
        for k in range(self.n_blocks):
            # Adaptive scaling factor for block k
            lambda_k = self.lambda_val * (block_variances[k] / V_bar)
            block_features = block_features_list[k]

            # Apply rotations on each qubit using the block's features
            for j in range(self.n_qubits):
                # For qubit j, use features: f_{k,2j} and f_{k,2j+1}
                angle_rz = 2 * np.pi * lambda_k * block_features[2 * j]
                angle_ry = 2 * np.pi * lambda_k * block_features[2 * j + 1]
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RY(phi=angle_ry, wires=[j])

            # Apply local star entanglement: controlled-Z gates from central qubit (qubit 0) to all others
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])

        # Apply global star entanglement across all qubits
        for target in range(1, self.n_qubits):
            qml.CZ(wires=[0, target])
