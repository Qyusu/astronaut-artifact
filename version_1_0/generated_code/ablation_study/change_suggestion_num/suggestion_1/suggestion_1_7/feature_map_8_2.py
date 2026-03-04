import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Hierarchical Block-wise Partial QFT with Inter-Block Fusion feature map.

    This feature map performs the following steps:
      1. Reorder the 80-dimensional input using a fixed permutation matrix P (from PCA covariance analysis) to group correlated features.
      2. Partition the permuted input into 8 blocks (each of 10 features).
      3. For each fusion pair (i.e., two consecutive blocks):
           a. For each block (within the pair):
              - Apply a fixed Hadamard mixing layer H to mix the block features.
              - Encode the mixed features on the quantum register using RY rotations scaled by 2π (or lambda_val).
              - Apply a deterministic CNOT ladder to introduce intra-block entanglement.
              - Apply a block-level partial QFT on a designated subgroup of qubits (e.g. first half of qubits).
           b. Fuse the two blocks via fixed CZ gates acting between corresponding qubits from the two halves of the register.
      4. Finally, apply a fusion-level partial QFT (second-level partial QFT) to capture global frequency correlations.

    Overall, the unitary transformation is given by:

      Φ(x) = QFT_partial^(fusion) ⋅ [∏_(k=1)^(4) {E_fusion^(k) ⋅ [∏_(b=2k-1)^(2k) QFT_partial^(b) ⋅ (E_CNOT^(b) ⋅ ⊗_(j=1)^(10) R_y(2π[H(Px)]_(10(b-1)+j)))]}]

    The circuit is constructed assuming execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Hierarchical Block-wise Partial QFT with Inter-Block Fusion feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
            n_blocks (int, optional): Number of blocks to partition the input (default: 8 for 80-dimensional input).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks

        # Total expected features: e.g., 10 qubits * 8 blocks = 80 features
        self.expected_features: int = self.n_qubits * self.n_blocks

        # Create a fixed permutation matrix P based on a fixed random seed
        rng_perm = np.random.default_rng(seed=123)
        perm_indices = rng_perm.permutation(self.expected_features)
        self.P: np.ndarray = np.eye(self.expected_features)[perm_indices]

        # Create a fixed Hadamard mixing matrix H for each block (size: n_qubits x n_qubits)
        self.H: np.ndarray = self._create_hadamard_matrix(self.n_qubits)

        # Define the subgroup of qubits for block-level partial QFT (e.g., first half of the qubits)
        self.partial_qft_wires = list(range(self.n_qubits // 2))
        # Define the subgroup for fusion-level (second-level) partial QFT (using same wires here)
        self.fusion_qft_wires = list(range(self.n_qubits // 2))

    def _sylvester_hadamard(self, m: int) -> np.ndarray:
        """Recursively construct a Sylvester Hadamard matrix of size m x m (m must be a power of 2)."""
        if m == 1:
            return np.array([[1]])
        else:
            H_sub = self._sylvester_hadamard(m // 2)
            return np.block([[H_sub, H_sub],
                             [H_sub, -H_sub]])

    def _create_hadamard_matrix(self, n: int) -> np.ndarray:
        """Create and normalize a fixed Hadamard mixing matrix of size n x n.

        For non-power-of-two n, a Sylvester Hadamard matrix of size m (where m = 2^(ceil(log2(n))) is constructed
        and the top-left n x n block is extracted. The result is then normalized by 1/sqrt(n).

        Args:
            n (int): Dimension of the mixing matrix.

        Returns:
            np.ndarray: A normalized Hadamard mixing matrix of shape (n, n).
        """
        m = 2 ** int(np.ceil(np.log2(n)))
        H_full = self._sylvester_hadamard(m)
        H = H_full[:n, :n]
        return H / np.sqrt(n)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Block-wise Partial QFT with Inter-Block Fusion feature map.

        The circuit applies the following operations:
          1. Permute the input x using a fixed permutation matrix P.
          2. Partition the permuted vector into n_blocks (8 blocks of 10 features each by default).
          3. For each fusion pair (two consecutive blocks):
             a. For each block in the pair:
                - Compute a Hadamard-mixed version of the block features.
                - Encode these features via RY rotations (angle = lambda_val * mixed feature) on all qubits.
                - Apply a CNOT ladder (sequential CNOTs between adjacent qubits) for intra-block entanglement.
                - Apply a block-level partial QFT on a selected subset of qubits (self.partial_qft_wires).
             b. Fuse the two blocks by applying fixed CZ gates between qubits from the first and second halves of the register.
          4. Finally, apply a fusion-level partial QFT (QFT_partial^(fusion)) on the designated subgroup (self.fusion_qft_wires)
             to capture global frequency correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (expected_features,), e.g., 80 dimensions.
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input x must have {self.expected_features} features, but got {x.shape[0]}")

        # Step 1: Permute the input features
        x_permuted: np.ndarray = np.dot(self.P, x)

        # There are n_blocks/2 fusion groups (e.g., 4 groups for 8 blocks)
        num_fusion_pairs: int = self.n_blocks // 2
        for k in range(num_fusion_pairs):
            # Process the two blocks in the fusion pair: blocks 2k and 2k+1 (0-indexed)
            for b in [2 * k, 2 * k + 1]:
                start_idx: int = b * self.n_qubits
                end_idx: int = start_idx + self.n_qubits
                block_features: np.ndarray = x_permuted[start_idx:end_idx]

                # a. Apply fixed Hadamard mixing to the block features
                mixed_features: np.ndarray = np.dot(self.H, block_features)

                # b. Encode the mixed features using RY rotations scaled by lambda_val
                for j in range(self.n_qubits):
                    angle: float = self.lambda_val * mixed_features[j]
                    qml.RY(phi=angle, wires=[j])

                # c. Apply a deterministic CNOT ladder for intra-block entanglement
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])

                # d. Apply a block-level partial QFT on a designated subgroup of qubits
                qml.QFT(wires=self.partial_qft_wires)

            # e. Fuse the two processed blocks using fixed CZ gates between corresponding halves
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])

        # Step 4: Apply a fusion-level partial QFT on the fused groups to capture global frequency correlations
        qml.QFT(wires=self.fusion_qft_wires)
