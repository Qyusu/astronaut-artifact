import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Reordered Sequential Dual-Layer Ring Map with Mean-Augmented Scaling

    This feature map processes an 80-dimensional PCA-reduced input by splitting it into eight non-overlapping
    blocks of 10 features each. For each block l, two sequential layers of single-qubit RY rotations are applied.
    The rotation angles for the first (αₗ) and second (βₗ) layers are computed as:

       αₗ = c₁ * (Var(x^(l)) + Mean(x^(l))) / (maxₖ {Var(x^(k)) + Mean(x^(k))} + ε)
       βₗ = c₂ * (Var(x^(l)) + Mean(x^(l))) / (maxₖ {Var(x^(k)) + Mean(x^(k))} + ε)

    An intra-block CNOT ladder is inserted between the two rotation layers to capture local feature correlations.
    Before applying these sequential layers, the eight blocks are reordered according to a fixed permutation P
    (ranking blocks by descending discriminative score, where the score is Var + Mean). Finally, a global
    entanglement layer is applied via a ring topology using CZ gates acting on adjacent qubits.

    Note:
      - Although the input is 80-dimensional, the circuit is executed on a fixed 10-qubit register via sequential
        data re-uploading. 
      - The n_qubits parameter must be set to 10 for this design.

    Args:
        n_qubits (int): Total number of qubits in the register (must be 10).
        c1 (float, optional): Scaling constant for the first RY rotation layer. Default is 1.0.
        c2 (float, optional): Scaling constant for the second RY rotation layer. Default is 1.0.
        epsilon (float, optional): Small constant for numerical stability in normalization. Default is 1e-8.
    """

    def __init__(self, n_qubits: int, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8) -> None:
        """Initialize the Reordered Sequential Dual-Layer Ring Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. For this feature map, it must be 10.
            c1 (float, optional): Scaling constant for the first RY layer. Default is 1.0.
            c2 (float, optional): Scaling constant for the second RY layer. Default is 1.0.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("For the Reordered Sequential Dual-Layer Ring Map, n_qubits must be 10.")

        self.n_qubits: int = n_qubits
        self.input_dim: int = 80  # The input is expected to have 80 features (8 blocks of 10 features)
        self.num_blocks: int = 8
        self.block_size: int = 10
        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Reordered Sequential Dual-Layer Ring Map with Mean-Augmented Scaling.

        The input x is split into eight blocks. For each block, the circuit applies:
          1. A first RY rotation layer (with angles = αₗ * x) on each qubit.
          2. An intra-block CNOT ladder to entangle the qubits locally.
          3. A second RY rotation layer (with angles = βₗ * x) on each qubit.
        Here, αₗ and βₗ are computed based on the block's discriminative score (variance + mean) normalized by the
        maximum score across blocks (plus a small epsilon for stability). The blocks are processed in descending order of
        their scores. Finally, a global entanglement layer is applied using a CZ ring connecting adjacent qubits.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, got {x.shape[0]}.")

        # Reshape the input into 8 blocks of 10 features each
        blocks = np.reshape(x, (self.num_blocks, self.block_size))

        # Compute the discriminative score for each block: score = Var(block) + Mean(block)
        block_metrics = []
        for block in blocks:
            score = np.var(block) + np.mean(block)
            block_metrics.append(score)

        # Determine the maximum metric among all blocks for normalization
        max_metric = max(block_metrics)

        # Compute scaling factors for each block based on its score
        # αₗ = c1 * (score / (max_metric + epsilon))
        # βₗ = c2 * (score / (max_metric + epsilon))
        alpha_list = [self.c1 * (score / (max_metric + self.epsilon)) for score in block_metrics]
        beta_list = [self.c2 * (score / (max_metric + self.epsilon)) for score in block_metrics]

        # Determine the fixed permutation P that orders blocks by descending discriminative score
        permutation = np.argsort(-np.array(block_metrics))

        # Process each block in the reordered sequence via sequential data re-uploading
        for idx in permutation:
            block = blocks[idx]
            alpha = alpha_list[idx]
            beta = beta_list[idx]

            # First RY rotation layer: rotate each qubit by angle = alpha * feature_value
            for j in range(self.block_size):
                angle = alpha * block[j]
                qml.RY(phi=angle, wires=[j])

            # Intra-block entanglement: apply a CNOT ladder across the 10 qubits
            for j in range(self.block_size - 1):
                qml.CNOT(wires=[j, j + 1])

            # Second RY rotation layer: rotate each qubit by angle = beta * feature_value
            for j in range(self.block_size):
                angle = beta * block[j]
                qml.RY(phi=angle, wires=[j])

        # Global entanglement: apply a CZ ring on the 10-qubit register
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring
        qml.CZ(wires=[self.n_qubits - 1, 0])
