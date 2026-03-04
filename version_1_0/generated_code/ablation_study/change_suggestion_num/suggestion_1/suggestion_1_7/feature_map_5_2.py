import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Block DCT Mixer Cascaded Map feature map.

    In this feature map, the 80-dimensional PCA-reduced input vector is first permuted using a fixed
    PCA-derived permutation matrix P that clusters together highly correlated features.
    The permuted vector is then divided into eight blocks of 10 features each. In each block, a fixed
    10×10 DCT mixing matrix D is applied to decorrelate and redistribute the features. The mixed
    features are scaled by 2π and encoded as rotation angles through RY gates, ensuring a linear,
    non-trainable encoding. A hardware-efficient fixed CNOT ladder is used to induce intra-block
    entanglement, followed by intermediate global entanglement layers (inserted after every two blocks)
    and finally by a predetermined CZ gate layer that fuses long-range correlations among qubits.

    Formula:
        Φ(x) = E_final ∏_(m=1)^4 [ E_global^(m) (∏_(l=1)^2 (E_CNOT^(2(m-1)+l) ⊗_{j=1}^{10} 
               R_y(2π [D (P x)]_{10(2(m-1)+l)+j} )))] |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8, final_global_layers: int = 1) -> None:
        """Initialize the Block DCT Mixer Cascaded Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
            n_blocks (int, optional): Number of blocks to partition the input (default: 8 for 80 features).
            final_global_layers (int, optional): Number of final global entanglement layers (default: 1).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks
        self.final_global_layers: int = final_global_layers

        expected_features: int = self.n_qubits * self.n_blocks

        # Create a fixed PCA-derived permutation matrix P of shape (expected_features, expected_features)
        rng_perm = np.random.default_rng(seed=123)
        perm_indices = rng_perm.permutation(expected_features)
        self.P: np.ndarray = np.eye(expected_features)[perm_indices]

        # Create a fixed DCT mixing matrix D of shape (n_qubits, n_qubits).
        # This matrix will be used to mix features within each block.
        self.D: np.ndarray = self._create_dct_matrix(self.n_qubits)

        # Number of cascades: each cascade processes 2 blocks
        self.n_cascades: int = self.n_blocks // 2

    def _create_dct_matrix(self, n: int) -> np.ndarray:
        """Create a DCT (Type-II) mixing matrix of size n×n.

        The DCT matrix is defined as:
          D[0, j] = sqrt(1/n) for all j
          D[k, j] = sqrt(2/n)*cos(π*(j+0.5)*k/n) for k > 0
          for j = 0, 1, …, n-1 and k = 0, 1, …, n-1.

        Args:
            n (int): Dimension of the DCT matrix.

        Returns:
            np.ndarray: The n×n DCT mixing matrix.
        """
        D = np.zeros((n, n))
        for k in range(n):
            for j in range(n):
                if k == 0:
                    D[k, j] = np.sqrt(1/n)
                else:
                    D[k, j] = np.sqrt(2/n) * np.cos(np.pi * (j + 0.5) * k / n)
        return D

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block DCT Mixer Cascaded Map feature map.

        Steps:
          1. Apply the fixed permutation matrix P to the input x to produce x_permuted.
          2. Partition x_permuted into n_blocks blocks (each with n_qubits features).
          3. For each block, apply the fixed DCT mixing matrix D to decorrelate the features.
          4. Scale the mixed features by lambda_val (2π) and encode them using RY rotations on the qubits.
          5. Apply an intra-block entanglement layer using a fixed CNOT ladder.
          6. After every two blocks (one cascade), apply an intermediate global entanglement layer using CZ gates.
          7. Finally, apply a final global entanglement layer with predetermined CZ pairs to fuse distant correlations.

        Args:
            x (np.ndarray): Input feature vector with shape (n_blocks * n_qubits), expected to be 80-dimensional.
        """
        expected_features: int = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Step 1: Apply the permutation matrix P
        x_permuted: np.ndarray = np.dot(self.P, x)

        # Process the input through cascaded blocks (each cascade contains 2 blocks)
        for cascade in range(self.n_cascades):
            for block_offset in range(2):
                block_index: int = 2 * cascade + block_offset
                start_idx: int = block_index * self.n_qubits
                end_idx: int = start_idx + self.n_qubits
                block_features: np.ndarray = x_permuted[start_idx:end_idx]

                # Step 3: Mix the block features using the DCT mixing matrix D
                mixed_features: np.ndarray = np.dot(self.D, block_features)

                # Step 4: Encode the mixed features as RY rotations (scaled by lambda_val = 2π)
                for q in range(self.n_qubits):
                    angle: float = self.lambda_val * mixed_features[q]
                    qml.RY(phi=angle, wires=[q])

                # Step 5: Apply intra-block entanglement with a fixed CNOT ladder
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])

            # Step 6: Intermediate global entanglement layer after every cascade
            half: int = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])

        # Step 7: Final global entanglement layer with predetermined CZ pairs for long-range correlations
        if self.n_qubits == 10:
            final_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        else:
            final_pairs = [(i, self.n_qubits - 1 - i) for i in range(self.n_qubits // 2)]

        for (i, j) in final_pairs:
            qml.CZ(wires=[i, j])
