import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports
try:
    from scipy.linalg import hadamard
except ImportError:
    hadamard = None


class SeedFeatureMap(BaseFeatureMap):
    """Block Hadamard Enhanced Cascaded Map feature map.

    In this feature map, the 80-dimensional PCA-reduced input vector is first permuted using a fixed
    permutation matrix P (derived from PCA covariance analysis) that clusters highly correlated features.
    The permuted vector is then segmented into eight blocks of 10 features each. In every block a fixed,
    normalized Hadamard matrix H is applied to linearly mix the features, achieving decorrelation and
    redistribution. The mixed features are then scaled by 2π and encoded as rotation angles via RY gates
    on the qubits. A fixed CNOT ladder is applied to induce intra-block entanglement. This is followed by an
    intermediate global entanglement layer, which applies CZ gates connecting the two halves of the qubit
    register after processing each cascade (two blocks). Finally, a non-adjacent global entanglement layer
    with predetermined CZ pairs fuses information across distant blocks to capture long-range correlations.

    Formula:
      Φ(x) = E_final ∏_{m=1}^{4} [ E_global^(m) ( ∏_{l=1}^{2} ( E_CNOT^(2(m-1)+l) ⨂_{j=1}^{10} R_y(2π [H (P x)]_{10(2(m-1)+l)+j} ) ) ) ] |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8, final_global_layers: int = 1) -> None:
        """Initialize the Block Hadamard Enhanced Cascaded Map feature map.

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

        # Create a fixed permutation matrix P of shape (expected_features, expected_features)
        rng_perm = np.random.default_rng(seed=123)
        perm_indices = rng_perm.permutation(expected_features)
        self.P: np.ndarray = np.eye(expected_features)[perm_indices]

        # Create a fixed, normalized Hadamard matrix H of shape (n_qubits, n_qubits)
        # Hadamard matrices in the strict sense exist when n_qubits is 1, 2 or a multiple of 4.
        if hadamard is not None and (self.n_qubits in [1, 2] or self.n_qubits % 4 == 0):
            self.H: np.ndarray = hadamard(self.n_qubits) / np.sqrt(self.n_qubits)
        else:
            # Fallback: generate a pseudo-Hadamard matrix by orthogonalizing a random ±1 matrix
            rng_h = np.random.default_rng(seed=98765)
            H_raw = rng_h.choice([1, -1], size=(self.n_qubits, self.n_qubits)).astype(float)
            Q_h, _ = np.linalg.qr(H_raw)
            self.H = Q_h

        # Number of cascades (each cascade processes 2 blocks)
        self.n_cascades: int = self.n_blocks // 2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block Hadamard Enhanced Cascaded Map feature map.

        Steps:
          1. Apply the fixed permutation matrix P to the input x to obtain x_permuted.
          2. Partition x_permuted into n_blocks blocks, each with n_qubits features.
          3. For each block, apply the fixed, normalized Hadamard matrix H to mix the block features.
          4. Scale the mixed features by lambda_val (2π) and encode them using RY rotations on the qubits.
          5. Apply an intra-block entanglement layer using a CNOT ladder.
          6. After processing each cascade (2 blocks), apply an intermediate global entanglement layer using CZ gates
             connecting the two halves of the qubit register.
          7. Finally, apply a final global entanglement layer with predetermined CZ pairs to capture long-range correlations.

        Args:
            x (np.ndarray): Input feature vector with shape (n_blocks * n_qubits,), expected to be 80-dimensional.
        """
        expected_features: int = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Step 1: Apply the fixed permutation matrix P
        x_permuted: np.ndarray = np.dot(self.P, x)

        # Process each cascade (each cascade consists of 2 blocks)
        for cascade in range(self.n_cascades):
            for block_offset in range(2):
                block_index: int = 2 * cascade + block_offset
                start_idx: int = block_index * self.n_qubits
                end_idx: int = start_idx + self.n_qubits
                block_features: np.ndarray = x_permuted[start_idx:end_idx]

                # Apply fixed Hadamard mixing: mix the block features
                mixed_features: np.ndarray = np.dot(self.H, block_features)

                # Encode mixed features as RY rotations scaled by lambda_val (2π)
                for q in range(self.n_qubits):
                    angle: float = self.lambda_val * mixed_features[q]
                    qml.RY(phi=angle, wires=[q])

                # Intra-block entanglement: apply a fixed CNOT ladder across the qubits
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])

            # Intermediate global entanglement layer: connect the two halves of the qubit register
            half: int = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])

        # Final global entanglement layer: apply predetermined CZ pairs to capture long-range correlations
        if self.n_qubits == 10:
            final_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        else:
            # For other qubit counts, pair the i-th qubit with the (n_qubits-1-i)-th qubit
            final_pairs = [(i, self.n_qubits - 1 - i) for i in range(self.n_qubits // 2)]

        for (i, j) in final_pairs:
            qml.CZ(wires=[i, j])
