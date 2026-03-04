import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hadamard Partial QFT Cascaded Map feature map.

    This feature map implements the following procedure:
      1. A fixed permutation matrix P reorders the 80-dimensional input, clustering correlated features.
      2. The permuted vector is partitioned into n_blocks (default: 8 blocks of 10 features each).
      3. Within each block, a fixed Hadamard mixing layer H (computed as a deterministic orthonormal matrix)
         decorrelates and redistributes the features.
      4. The mixed features are scaled by a factor (default 2π) and encoded onto qubits using non-trainable RY rotations.
      5. A local CNOT ladder is applied to generate intra-block entanglement.
      6. After every two blocks (a cascade), an intermediate global CZ entanglement layer is applied to link blocks.
      7. A final global CZ entanglement layer with a predetermined pattern reinforces non-local correlations.
      8. A truncated (partial) QFT is applied on the first half of the qubits to extract frequency-domain features.

    The overall transformation is given by:
      Φ(x) = QFT_partial · E_global_final ∏_(m=1)^(4) [ E_global^(m) (∏_(l=1)^(2) E_CNOT^(2(m-1)+l)( ⊗_(j=1)^(10) R_y(2π [H (P x)]_(10(2(m-1)+l)+j) ) )]
    """

    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Hadamard Partial QFT Cascaded Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
            n_blocks (int, optional): Number of blocks to partition the 80-dimensional input (default: 8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks

        # Total number of features expected in the input vector
        expected_features: int = self.n_qubits * self.n_blocks

        # Create a fixed permutation matrix P of shape (expected_features, expected_features) with a fixed seed
        rng_perm = np.random.default_rng(seed=123)
        perm_indices = rng_perm.permutation(expected_features)
        self.P: np.ndarray = np.eye(expected_features)[perm_indices]

        # Create a fixed Hadamard mixing matrix H for each block (of shape n_qubits x n_qubits)
        self.H: np.ndarray = self._create_hadamard_matrix(self.n_qubits)

        # Determine the number of cascades (each cascade processes 2 blocks)
        self.n_cascades: int = self.n_blocks // 2

    def _create_hadamard_matrix(self, n: int) -> np.ndarray:
        """Create a fixed 'Hadamard' mixing matrix for a block of features.

        Since a strict Hadamard matrix may not exist for n not equal to 2 or multiples of 4, we construct a
        deterministic orthonormal matrix via a QR decomposition of a fixed matrix whose entries are defined by (-1)^(i*j).

        Args:
            n (int): Dimension of the mixing matrix.

        Returns:
            np.ndarray: An orthonormal mixing matrix of shape (n, n).
        """
        A = np.empty((n, n))
        for i in range(n):
            for j in range(n):
                A[i, j] = (-1) ** (i * j)
        Q, _ = np.linalg.qr(A)
        return Q

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hadamard Partial QFT Cascaded Map feature map.

        The circuit proceeds as follows:
          1. Apply a fixed permutation matrix P to reorder the input features.
          2. Partition the permuted vector into n_blocks (default: 8 blocks of 10 features each).
          3. For each block, apply the fixed Hadamard mixing matrix H to mix the features.
          4. Scale the mixed features by lambda_val (default: 2π) and encode them using RY rotations.
          5. Apply a local CNOT ladder for intra-block entanglement.
          6. After processing two blocks (a cascade), apply an intermediate global CZ entanglement layer.
          7. Apply a final global CZ entanglement layer with a predetermined pattern.
          8. Apply a truncated (partial) QFT on the first half of the qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (n_blocks * n_qubits,).
        """
        expected_features: int = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Step 1: Permute the input features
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

                # Step 4: Scale and encode the mixed features using RY rotations
                for q in range(self.n_qubits):
                    angle: float = self.lambda_val * mixed_features[q]
                    qml.RY(phi=angle, wires=[q])

                # Step 5: Apply a local CNOT ladder for intra-block entanglement
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])

            # Step 6: Intermediate global entanglement layer using CZ gates
            half: int = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])

        # Step 7: Final global entanglement layer with a predetermined pattern
        if self.n_qubits == 10:
            final_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        else:
            final_pairs = [(i, self.n_qubits - 1 - i) for i in range(self.n_qubits // 2)]
        for (i, j) in final_pairs:
            qml.CZ(wires=[i, j])

        # Step 8: Apply a truncated (partial) QFT on the first half of the qubits
        partial_wires = list(range(self.n_qubits // 2))
        qml.QFT(wires=partial_wires)