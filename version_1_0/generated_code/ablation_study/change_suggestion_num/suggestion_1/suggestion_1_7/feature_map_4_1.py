import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Covariance-Permutation Cascaded Map feature map.

    This feature map implements the idea of the Covariance-Permutation Cascaded Map.
    Initially, a fixed permutation matrix P (obtained from robust covariance analysis) is used to
    reorder the 80 PCA-reduced features in order to group highly correlated dimensions. The permuted
    vector x' = P x is then partitioned into eight contiguous blocks of 10 features each. Within each
    block, features are scaled by 2π and embedded into the circuit via RY rotations. A fixed CNOT ladder
    is applied to generate intra-block entanglement. After every two blocks (i.e., one cascade), an
    intermediate global entanglement layer, implemented with CZ gates, couples paired qubits to blend
    adjacent block information. Finally, a dedicated global entanglement layer couples non-adjacent qubits
    (using a set of predetermined CZ gate pairs) to capture long-range correlations.

    Overall, the circuit implements the following mapping:
    
      Φ(x) = E_final * ∏_{m=1}^{4} [ E_global^(m) ( ∏_{l=1}^{2} E_CNOT^(2(m-1)+l) ⨂_{j=1}^{10} RY(2π * (P x)_{10(2(m-1)+l)+j}) ) ] |0>^(⊗10)

    where P is the fixed permutation matrix from a robust covariance analysis.
    """
    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Covariance-Permutation Cascaded Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
            n_blocks (int, optional): Number of blocks to partition the input (default: 8 for 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks
        self.n_cascades: int = n_blocks // 2  # Each cascade processes two blocks

        expected_features = self.n_qubits * self.n_blocks
        # Compute a fixed permutation from robust covariance analysis (simulated here with a fixed random seed)
        rng = np.random.default_rng(seed=42)
        self.permutation: np.ndarray = rng.permutation(expected_features)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Covariance-Permutation Cascaded Map feature map.

        Steps:
          1. Permute the input x using the fixed permutation matrix P.
          2. Partition the permuted vector into eight contiguous blocks of 10 features each.
          3. For each block:
             - Scale features by lambda_val (default 2π) and encode using RY rotations on the qubits.
             - Apply an intra-block entanglement layer using a CNOT ladder.
          4. After every two blocks (one cascade), apply an intermediate global entanglement layer using CZ gates.
          5. Finally, apply a final global entanglement layer that couples non-adjacent qubits to capture long-range correlations.

        Args:
            x (np.ndarray): Input feature vector with shape (n_blocks * n_qubits, ) i.e., 80 features.

        Raises:
            ValueError: If the input does not have the expected number of features.
        """
        expected_features = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Apply the fixed permutation to reorder the features
        x_permuted = x[self.permutation]

        # Process cascades: each cascade consists of two consecutive blocks
        for cascade in range(self.n_cascades):
            for block_offset in range(2):
                block_index = 2 * cascade + block_offset
                start_idx = block_index * self.n_qubits
                # Encode the features into the circuit using RY rotations
                for q in range(self.n_qubits):
                    angle = self.lambda_val * x_permuted[start_idx + q]
                    qml.RY(phi=angle, wires=[q])
                
                # Intra-block entanglement: apply a CNOT ladder
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])
            
            # Intermediate global entanglement layer for the cascade
            half = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])
        
        # Final global entanglement layer: predetermined CZ pairs coupling non-adjacent qubits
        final_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        for (i, j) in final_pairs:
            qml.CZ(wires=[i, j])
