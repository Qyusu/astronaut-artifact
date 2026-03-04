import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Adaptive Block Frequency Filter Cascaded Map feature map.

    This feature map applies the following steps:
      1. Permute the 80-dimensional input using a fixed permutation matrix P (obtained via robust PCA).
      2. Segment the permuted input into adaptively determined, non-uniform blocks (predefined here for demonstration).
      3. For each block:
           a. Apply a block-specific Hadamard mixing to linearly redistribute the features.
           b. Encode the mixed features on the quantum register using non‐trainable RY rotations scaled by 2π.
              If the number of features in the block does not match the number of qubits, the vector is padded or truncated.
           c. Apply a fixed CNOT ladder to induce strong intra‐block entanglement.
           d. Apply an optimized block‐wise partial QFT on a selected subset of qubits.
           e. Apply a predetermined diagonal frequency filter F to accentuate key frequency components.
      4. Finally, apply fixed CZ gates to provide global entanglement across all qubits.

    The overall unitary is given by:

      Φ(x) = E_global ∏_(b∈B) [F · QFT_partial^(b) · E_CNOT^(b) · (⊗_(j∈block(b)) RY(2π·[H(Px)]_j))] |0⟩^(⊗N)

    This implementation assumes execution on a 10-qubit simulator and an input of 80 features.
    """

    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi) -> None:
        """Initialize the Adaptive Block Frequency Filter Cascaded Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        
        # Total expected features is 80
        self.expected_features: int = 80
        
        # Step 1: Fixed permutation matrix P (80x80) using a fixed random seed
        rng = np.random.default_rng(seed=123)
        perm_indices = rng.permutation(self.expected_features)
        self.P: np.ndarray = np.eye(self.expected_features)[perm_indices]
        
        # Step 2: Adaptive non-uniform block segmentation (predefined here for demonstration)
        # Each tuple represents (start_index, end_index) within the permuted feature vector.
        # Example segmentation: block sizes of 8, 12, 10, 14, 8, 10, 8, 10 summing to 80.
        self.blocks = [(0, 8), (8, 20), (20, 30), (30, 44), (44, 52), (52, 62), (62, 70), (70, 80)]
        
        # Define the subset of qubits for block-level partial QFT (e.g., first half of the qubits)
        self.partial_qft_wires = list(range(self.n_qubits // 2))
        
        # Predetermined diagonal frequency filter F based on refined PCA eigenvalues.
        # Here we simulate F as a diagonal unitary on the subspace of dimension 2^(|partial_qft_wires|).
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
        """Construct the quantum circuit for the Adaptive Block Frequency Filter Cascaded Map feature map.

        The circuit performs the following operations:
          1. Permutes the input x using a fixed permutation matrix P.
          2. Segments the permuted input into adaptively determined, non-uniform blocks.
          3. For each block:
             a. Applies a block-specific Hadamard mixing.
             b. Encodes the processed features via non‐trainable RY rotations (scaled by lambda_val) 
                on the quantum register. The block vector is mapped to a vector of length n_qubits via padding/truncation.
             c. Applies a fixed CNOT ladder for intra‐block entanglement.
             d. Applies an optimized block‐wise partial QFT on the designated subset of qubits.
             e. Applies a predetermined diagonal frequency filter F on the same subset.
          4. Finally, applies fixed CZ gate-based global entanglement across all qubits.

        Args:
            x (np.ndarray): Input feature vector with 80 features.
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input x must have {self.expected_features} features, but got {x.shape[0]}")

        # Step 1: Permute the input features
        x_permuted: np.ndarray = np.dot(self.P, x)

        # Process each adaptively determined block
        for (start_idx, end_idx) in self.blocks:
            block_features: np.ndarray = x_permuted[start_idx:end_idx]
            block_size: int = end_idx - start_idx

            # a. Apply block-specific Hadamard mixing
            H_block: np.ndarray = self._create_hadamard_matrix(block_size)
            mixed_features: np.ndarray = np.dot(H_block, block_features)

            # b. Map the mixed features to a vector of length n_qubits (pad or truncate as needed)
            encoded_angles: np.ndarray = self._pad_to_n_qubits(mixed_features, self.n_qubits)

            # c. Encode features via non‐trainable RY rotations scaled by lambda_val
            for j in range(self.n_qubits):
                angle: float = self.lambda_val * encoded_angles[j]
                qml.RY(angle, wires=j)

            # d. Apply a fixed CNOT ladder for strong intra‐block entanglement
            for ctrl in range(self.n_qubits - 1):
                qml.CNOT(wires=[ctrl, ctrl + 1])

            # e. Apply the optimized block‐wise partial QFT on a subset of qubits
            qml.QFT(wires=self.partial_qft_wires)

            # f. Apply the predetermined diagonal frequency filter F on the same subset
            qml.QubitUnitary(self.F, wires=self.partial_qft_wires)

        # Step 4: Apply fixed CZ gate-based global entanglement across all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])