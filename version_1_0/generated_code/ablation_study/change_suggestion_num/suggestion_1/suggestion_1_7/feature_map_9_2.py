import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Hierarchical Adaptive Fusion with Frequency Emphasis Map feature map.

    This feature map implements a hierarchical encoding strategy described as follows:
      1. Reorder the 80-dimensional normalized input using a fixed permutation matrix P, clustering
         features with high mutual correlations.
      2. Segment the reordered input into adaptively clustered, non-uniform blocks (using offline
         covariance and spectral clustering; here, predefined for demonstration).
      3. For each fusion group (a collection of blocks):
           a. For each block in the group:
               i. Apply a fixed Hadamard mixer H to redistribute the local feature correlations.
              ii. Encode the mixed features using non‐trainable R_y rotations (scaled by 2π) after mapping
                  them (via padding or truncation) to a vector of length equal to the number of qubits.
             iii. Establish intra‐block entanglement via a fixed CNOT ladder.
           b. Fuse the blocks in the group using fixed CZ gates (E_fusion) to capture inter‐block correlations.
           c. Apply a fixed diagonal frequency filter F (derived from PCA eigenvalues) on a designated subset
              of qubits to emphasize important frequency components.
      4. Finally, apply an approximate partial Quantum Fourier Transform (QFT_{approx}^{fusion}) at
         the fusion stage to extract key frequency-domain features.

    The overall operation of the circuit is given by:

      Φ(x) = QFT_{approx}^{fusion} · ∏_{k=1}^{K} [ F · (E_{fusion}^{(k)} · ∏_{b ∈ B_k} (
                E_{CNOT}^{(b)} · (⊗_{j ∈ block(b)} R_y(2π · [H(Px)]_j))
              )) ] |0⟩^(⊗N)

    Note: This implementation assumes an input vector of 80 features and is designed to run on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi) -> None:
        """Initialize the Hierarchical Adaptive Fusion with Frequency Emphasis Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the R_y rotations (default: 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val

        # Total number of features from PCA
        self.expected_features: int = 80

        # Step 1: Fixed permutation matrix P (80x80) using a fixed random seed
        rng = np.random.default_rng(seed=123)
        perm_indices = rng.permutation(self.expected_features)
        self.P: np.ndarray = np.eye(self.expected_features)[perm_indices]

        # Step 2: Adaptive non-uniform block segmentation (predefined for demonstration)
        # Here we divide the 80 features into 8 blocks:
        self.blocks = [(0, 8), (8, 20), (20, 30), (30, 44), (44, 52), (52, 62), (62, 70), (70, 80)]

        # Hierarchical grouping: fuse blocks into groups. For example, 4 groups each containing 2 blocks:
        self.groups = [[0, 1], [2, 3], [4, 5], [6, 7]]

        # Define the subset of qubits for the approximate QFT at the fusion stage (e.g., first half of qubits)
        self.partial_qft_wires = list(range(self.n_qubits // 2))

        # Fixed diagonal frequency filter F based on the PCA eigenvalue distribution
        dim_filter = 2 ** len(self.partial_qft_wires)
        phases = np.linspace(0, np.pi, dim_filter)
        self.F = np.diag(np.exp(1j * phases))

    def _sylvester_hadamard(self, m: int) -> np.ndarray:
        """Recursively construct a Sylvester Hadamard matrix of size m x m (m must be a power of 2)."""
        if m == 1:
            return np.array([[1]])
        else:
            H_sub = self._sylvester_hadamard(m // 2)
            return np.block([[H_sub, H_sub],
                             [H_sub, -H_sub]])

    def _create_hadamard_matrix(self, n: int) -> np.ndarray:
        """Create and normalize a Hadamard mixing matrix of size n x n.

        If n is not a power of two, a Sylvester Hadamard matrix of size m = 2^(ceil(log2(n))) is constructed
        and the top-left n x n block is extracted. The result is then normalized by 1/sqrt(n).

        Args:
            n (int): Dimension of the mixing matrix.

        Returns:
            np.ndarray: A normalized Hadamard matrix of shape (n, n).
        """
        m = 2 ** int(np.ceil(np.log2(n)))
        H_full = self._sylvester_hadamard(m)
        H = H_full[:n, :n]
        return H / np.sqrt(n)

    def _pad_to_n_qubits(self, vec: np.ndarray, target: int) -> np.ndarray:
        """Pad or truncate the given vector to match the target length (n_qubits).

        Args:
            vec (np.ndarray): Input vector.
            target (int): Target length.

        Returns:
            np.ndarray: Vector of length 'target'.
        """
        if vec.shape[0] >= target:
            return vec[:target]
        else:
            pad_width = target - vec.shape[0]
            return np.concatenate([vec, np.zeros(pad_width)])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Adaptive Fusion with Frequency Emphasis Map feature map.

        The circuit performs the following operations:
          1. Reorders the input x using a fixed permutation matrix P.
          2. Segments the permuted input into adaptively clustered, non-uniform blocks.
          3. For each fusion group (combining multiple blocks):
             a. For each block in the group:
                i. Applies a fixed Hadamard mixer H to redistribute features.
               ii. Encodes the processed features using non‐trainable R_y rotations (scaled by lambda_val) after
                   mapping them (via padding/truncation) to a vector length equal to the number of qubits.
              iii. Applies a fixed CNOT ladder for intra‐block entanglement.
             b. Applies fixed CZ gates to fuse the blocks in the group (E_fusion), establishing global intra-group entanglement.
             c. Applies a fixed diagonal frequency filter F on a designated subset of qubits.
          4. Applies an approximate partial QFT at the fusion stage (QFT_{approx}^{fusion}).

        Args:
            x (np.ndarray): Input feature vector with 80 features.
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input x must have {self.expected_features} features, but got {x.shape[0]}")

        # Step 1: Permute the input features
        x_permuted: np.ndarray = np.dot(self.P, x)

        # Process each fusion group
        for group in self.groups:
            # Process each block within the current group
            for blk_idx in group:
                start_idx, end_idx = self.blocks[blk_idx]
                block_features: np.ndarray = x_permuted[start_idx:end_idx]
                block_size: int = end_idx - start_idx

                # a. Apply block-specific Hadamard mixing
                H_block: np.ndarray = self._create_hadamard_matrix(block_size)
                mixed_features: np.ndarray = np.dot(H_block, block_features)

                # b. Map the mixed features to a vector of length n_qubits (pad or truncate as needed)
                encoded_angles: np.ndarray = self._pad_to_n_qubits(mixed_features, self.n_qubits)

                # c. Encode features via non‐trainable R_y rotations scaled by lambda_val
                for j in range(self.n_qubits):
                    angle: float = self.lambda_val * encoded_angles[j]
                    qml.RY(phi=angle, wires=[j])

                # d. Intra-block entanglement using a fixed CNOT ladder
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])

            # e. Fusion entanglement for the group using fixed CZ gates
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])

            # f. Apply fixed diagonal frequency filter F on a designated subset of qubits
            qml.QubitUnitary(U=self.F, wires=self.partial_qft_wires)

        # g. Apply approximate partial QFT at the fusion stage
        qml.QFT(wires=self.partial_qft_wires)