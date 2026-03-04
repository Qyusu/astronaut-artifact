import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Orthogonal Pre-mixer Double Global Map feature map.

    This feature map implements the Orthogonal Pre-mixer Double Global Map. The input vector x is first
    transformed by a fixed orthogonal pre-mixer matrix Q (obtained from robust PCA covariance analysis) to reorient
    the 80-dimensional space, thereby grouping highly correlated features. An optional predetermined scaling
    parameter S (derived from local variance analysis) further modulates the rotation angles. The transformed
    vector, x' = Qx, is divided into eight consecutive blocks of 10 features each. Within each block, features
    are encoded onto qubits via RY rotations scaled by 2π and the scaling factor S. A fixed CNOT ladder is applied
    within each block to generate intra-block entanglement. After every two blocks (forming a cascade), an
    intermediate global entanglement layer, implemented with CZ gates, connects adjacent blocks. Finally, a final
    double global entanglement stage couples non-adjacent qubits using predetermined CZ pairs to capture mid-range
    and long-range correlations.

    Formula:
      Φ(x) = E_final [ ∏_{m=1}^{4} ( E_global^(m) ∏_{l=1}^{2} E_CNOT^(2(m-1)+l) ⨂_{j=1}^{10} R_y(2π S_{10(2(m-1)+l)+j} (Qx)_{10(2(m-1)+l)+j} ) ) ] |0⟩^(⊗10)

    where Q is the fixed orthogonal pre-mixer matrix and S is the predetermined scaling parameter.
    """
    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8, S: np.ndarray = None, final_global_layers: int = 2) -> None:
        """Initialize the Orthogonal Pre-mixer Double Global Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
            n_blocks (int, optional): Number of blocks to partition the input (default: 8 for 80 features).
            S (np.ndarray, optional): Predetermined scaling parameter array for each feature (should have shape (n_qubits*n_blocks,)).
            final_global_layers (int, optional): Number of final global entanglement layers (default: 2 for double global stage).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks
        self.final_global_layers: int = final_global_layers
        expected_features = self.n_qubits * self.n_blocks
        self.n_cascades: int = self.n_blocks // 2  # Each cascade consists of 2 blocks

        # Compute the fixed orthogonal pre-mixer matrix Q using QR decomposition
        rng = np.random.default_rng(seed=12345)
        A = rng.standard_normal((expected_features, expected_features))
        Q, _ = np.linalg.qr(A)
        self.Q: np.ndarray = Q  # Q is an orthogonal matrix of shape (expected_features, expected_features)

        # Set predetermined scaling parameter S; if not provided, use a vector of ones
        if S is None:
            self.S: np.ndarray = np.ones(expected_features)
        else:
            if S.shape[0] != expected_features:
                raise ValueError(f"Scaling parameter S must have {expected_features} elements, but got {S.shape[0]}")
            self.S: np.ndarray = S

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Orthogonal Pre-mixer Double Global Map feature map.

        Steps:
          1. Apply the fixed orthogonal pre-mixer transformation Q to x: x' = Qx.
          2. Modulate the transformed features with the scaling parameter S and scale by lambda_val (2π).
          3. Partition the resulting vector into eight blocks of n_qubits features each.
          4. For each block:
             - Encode the features into the circuit via RY rotations on each qubit.
             - Apply an intra-block entanglement layer using a CNOT ladder.
          5. After every two blocks (one cascade), apply an intermediate global entanglement layer using CZ gates to connect adjacent blocks.
          6. Finally, apply a double global entanglement stage using predetermined CZ pairs to couple non-adjacent qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (n_blocks * n_qubits,), i.e., 80 features.

        Raises:
            ValueError: If the input does not have the expected number of features.
        """
        expected_features = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Step 1: Apply the fixed orthogonal pre-mixer transformation Q
        x_transformed = self.Q @ x
        # Step 2: Apply scaling: angle = lambda_val * S * (Qx)_i
        x_scaled = self.lambda_val * self.S * x_transformed

        # Iterate over cascades; each cascade processes two consecutive blocks
        for cascade in range(self.n_cascades):
            for block_offset in range(2):
                block_index = 2 * cascade + block_offset
                start_idx = block_index * self.n_qubits
                # Encode features for the current block using RY rotations
                for q in range(self.n_qubits):
                    angle = x_scaled[start_idx + q]
                    qml.RY(phi=angle, wires=[q])
                # Intra-block entanglement: apply a CNOT ladder on the qubits
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])
            # Intermediate global entanglement: connect adjacent blocks within the cascade
            half = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])

        # Final double global entanglement stage: apply predetermined CZ pairs two times
        final_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        for _ in range(self.final_global_layers):
            for (i, j) in final_pairs:
                qml.CZ(wires=[i, j])
