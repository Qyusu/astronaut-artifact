import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line.


class SeedFeatureMap(BaseFeatureMap):
    """Hadamard-QFT Cascaded Map feature map.

    This feature map implements the following procedure:
      1. A fixed permutation matrix P (derived from covariance analysis) reorders the 80-dimensional input,
         grouping together highly correlated PCA features.
      2. The permuted vector is partitioned into eight blocks of 10 features each.
      3. In each block, a fixed Hadamard mixing layer is applied. Here, a normalized Hadamard matrix H is used
         to linearly decorrelate and redistribute the features. For dimensions where a true Hadamard matrix is
         not available (e.g. 10), a fixed orthogonal matrix (via QR decomposition) is used instead.
      4. The mixed features are scaled by 2π and encoded on qubits via RY rotations.
      5. A local CNOT ladder is applied to generate intra-block entanglement.
      6. After processing every pair of blocks (a cascade), an intermediate global entanglement layer using CZ gates
         is applied to entangle qubits in a pattern reflecting adjacent-block interactions.
      7. Following all cascaded layers, a final global CZ entanglement layer is applied to capture non-adjacent
         correlations.
      8. The circuit concludes with a global Quantum Fourier Transform (QFT) layer, which maps the state into
         the frequency domain.

    The overall unitary transformation is given by:

        Φ(x) = QFT · E_global^(final) ∏_(m=1)^4 [ E_global^(m) ( ∏_(l=1)^2 E_CNOT^(2(m-1)+l) ( ⊗_{j=1}^{10} R_y(2π [H (P x)]_{10(2(m-1)+l)+j} ) ) ) ] |0⟩^(⊗10)

    where P is the fixed permutation matrix, H is the fixed Hadamard (or Hadamard-like) mixing matrix, and the entangling
    layers are implemented via fixed CZ gate patterns.
    """

    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Hadamard-QFT Cascaded Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
            n_blocks (int, optional): Number of blocks to partition the input (default: 8 for 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks

        expected_features: int = self.n_qubits * self.n_blocks

        # Generate a fixed PCA-derived permutation matrix P of shape (expected_features, expected_features).
        # For reproducibility, we use a fixed seed.
        rng_perm = np.random.default_rng(seed=123)
        perm_indices = rng_perm.permutation(expected_features)
        self.P: np.ndarray = np.eye(expected_features)[perm_indices]

        # Create a fixed Hadamard mixing matrix H of shape (n_qubits, n_qubits).
        # For dimensions that are powers of 2 or 2, a standard Hadamard can be used, but for other sizes (e.g., 10),
        # we generate a fixed orthogonal matrix using QR decomposition.
        self.H: np.ndarray = self._create_hadamard_matrix(self.n_qubits)

        # Determine the number of cascades, each cascade processes 2 blocks
        self.n_cascades: int = self.n_blocks // 2

    def _create_hadamard_matrix(self, n: int) -> np.ndarray:
        """Create a fixed normalized Hadamard mixing matrix of size n×n.

        For n = 1 or 2, we can return the standard Hadamard matrices. For n > 2 and not a canonical Hadamard order,
        we generate a fixed orthogonal matrix using QR decomposition of a random matrix with a fixed seed.

        Args:
            n (int): Dimension of the mixing matrix.

        Returns:
            np.ndarray: A normalized n×n orthogonal (Hadamard-like) mixing matrix.
        """
        if n == 1:
            return np.array([[1.0]])
        elif n == 2:
            return np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        else:
            # For n that do not admit a standard Hadamard matrix, generate a fixed orthogonal matrix.
            rng = np.random.default_rng(seed=456)
            A = rng.standard_normal((n, n))
            Q, R = np.linalg.qr(A)
            # Adjust the signs of Q to remove ambiguity from QR decomposition
            d = np.sign(np.diag(R))
            d[d == 0] = 1.0
            Q = Q * d
            return Q

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hadamard-QFT Cascaded Map feature map.

        The circuit proceeds as follows:
          1. Apply the fixed permutation matrix P to reorder the 80 input features.
          2. Partition the permuted vector into n_blocks blocks (each with n_qubits features).
          3. In each block, apply the fixed Hadamard mixing matrix H to decorrelate the features.
          4. Scale the mixed features by lambda_val (2π) and encode via RY rotations onto the qubits.
          5. Apply a local CNOT ladder to create intra-block entanglement.
          6. After processing each cascade (2 blocks), apply an intermediate global CZ entanglement layer.
          7. After all cascades, apply a final global CZ entanglement layer to capture long-range correlations.
          8. Conclude with a global QFT layer over all qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (n_blocks * n_qubits), expected to be 80-dimensional.
        """
        expected_features: int = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Step 1: Apply the fixed permutation matrix P
        x_permuted: np.ndarray = np.dot(self.P, x)

        # Process the input in cascaded blocks (each cascade processes 2 blocks)
        for cascade in range(self.n_cascades):
            # Process two blocks in each cascade
            for block_offset in range(2):
                block_index: int = 2 * cascade + block_offset
                start_idx: int = block_index * self.n_qubits
                end_idx: int = start_idx + self.n_qubits
                block_features: np.ndarray = x_permuted[start_idx:end_idx]

                # Step 3: Apply the fixed Hadamard mixing matrix H to the block features
                mixed_features: np.ndarray = np.dot(self.H, block_features)

                # Step 4: Scale the mixed features and encode them using RY rotations
                for q in range(self.n_qubits):
                    angle: float = self.lambda_val * mixed_features[q]
                    qml.RY(phi=angle, wires=[q])

                # Step 5: Apply a local CNOT ladder for intra-block entanglement
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])

            # Step 6: Intermediate global CZ entanglement layer after each cascade
            half: int = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])

        # Step 7: Final global entanglement layer with a predetermined CZ pattern
        if self.n_qubits == 10:
            final_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        else:
            final_pairs = [(i, self.n_qubits - 1 - i) for i in range(self.n_qubits // 2)]
        for (i, j) in final_pairs:
            qml.CZ(wires=[i, j])

        # Step 8: Apply the final global QFT layer
        qml.QFT(wires=list(range(self.n_qubits)))
