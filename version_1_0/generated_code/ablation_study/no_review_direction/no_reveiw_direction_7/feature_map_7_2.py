import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Calibrated Global-Local Projection with 5-Block Segmentation and Ring Entanglement feature map.

    This feature map encodes an 80-dimensional classical input into a quantum circuit on n_qubits (executed on a 10-qubit simulator).
    It consists of the following steps:
      1. A layer of Hadamard gates creates an equal superposition on all qubits.
      2. A fixed, non-trainable 10×80 global projection matrix F (with elements F_{ji} = p_i/(∑_{k=1}^{80} p_k)) computes a global contribution:
            G_j = Σ_{i=1}^{80} F_{ji} x_i
         (Note: since F_{ji} is independent of the qubit index, G_j is the same for all qubits).
      3. The 80 features are uniformly divided into 5 blocks (each containing 16 features). For each block m, a local sum is computed:
            L_m = Σ_{i in block m} α_i x_i
         where α_i are scaling factors derived from PCA explained variance and globally normalized.
      4. Qubits are grouped into 5 pairs. For a qubit j assigned to block m, the rotation angle is determined by:
            θ_j = 2π [λ₁ · G_j + λ₂ · L_m]
         with calibration constants λ₁ and λ₂.
      5. Finally, a ring entanglement layer is applied using Controlled‑Z (CZ) gates between adjacent qubits, with the last qubit entangled with the first.

    Args:
        n_qubits (int): Number of qubits in the circuit (recommended 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of the input data (must be 80).
        lambda1 (float): Calibration constant for the global contribution (default 1.0).
        lambda2 (float): Calibration constant for the local contribution (default 1.0).
        explained_variances (np.ndarray, optional): A 1D array of PCA explained variances with shape (total_features,).
            If not provided, a default linearly spaced array between 0.1 and 1.0 is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, lambda1: float = 1.0, lambda2: float = 1.0,
                 explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.lambda1: float = lambda1
        self.lambda2: float = lambda2

        if total_features != 80:
            raise ValueError(f"total_features must be 80 for this feature map, got {total_features}.")

        # Set explained variances (p_i). If not provided, use a default linearly spaced array between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Normalize the explained variances to obtain scaling factors α_i
        total_variance: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_variance

        # Global projection matrix F of shape (n_qubits, total_features)
        # F_{ji} = p_i/(∑_{k=1}^{80} p_k) = α_i for all qubits j
        self.F: np.ndarray = np.tile(self.alpha, (n_qubits, 1))

        # Local segmentation: Partition the 80 features into 5 blocks, with each block of size 16
        self.num_blocks: int = 5
        self.block_size: int = self.total_features // self.num_blocks  # 80/5 = 16

        # Build assignment matrix A of shape (n_qubits, num_blocks).
        # For a 10-qubit system, group them into 5 pairs such that both qubits in a pair belong to the same block.
        group_size: int = self.n_qubits // self.num_blocks
        self.A: np.ndarray = np.zeros((self.n_qubits, self.num_blocks))
        for j in range(self.n_qubits):
            block_index: int = j // group_size
            if block_index >= self.num_blocks:
                block_index = self.num_blocks - 1
            self.A[j, block_index] = 1.0

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Dual-Calibrated Global-Local Projection with 5-Block Segmentation and Ring Entanglement.

        Steps:
          1. Apply Hadamard gates to all qubits to initialize an equal superposition state.
          2. Compute the global component for each qubit as:
                 G_j = Σ_{i=1}^{80} F_{ji} x_i
             (Note: F_{ji} = α_i, hence the global component is identical across qubits.)
          3. Divide the input x into 5 blocks (each containing 16 features) and compute local sums:
                 L_m = Σ_{i=16*m}^{16*m+15} α_i x_i   for m = 0,...,4
          4. For each qubit j assigned to block m (via the assignment matrix A), compute the rotation angle:
                 θ_j = 2π (λ₁ · G_j + λ₂ · L_m)
          5. Apply an R_y rotation on each qubit with the computed angle.
          6. Create a ring entanglement topology with Controlled‑Z (CZ) gates between adjacent qubits, closing the loop
             by connecting the last qubit to the first.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply Hadamard gate to each qubit to create an equal superposition state.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute the global component G_j for each qubit.
        # Since each row of F is identical (equal to alpha), all qubits share the same global component.
        global_component: float = np.dot(self.alpha, x)

        # Step 3: Compute local block sums L_m for each of the 5 blocks.
        local_sums = np.zeros(self.num_blocks)
        for m in range(self.num_blocks):
            start_index: int = m * self.block_size
            end_index: int = (m + 1) * self.block_size
            local_sums[m] = np.dot(self.alpha[start_index:end_index], x[start_index:end_index])

        # Step 4: For each qubit, determine its corresponding block and compute the rotation angle.
        for j in range(self.n_qubits):
            # Determine the block m for qubit j using the assignment matrix A
            m_index: int = int(np.argmax(self.A[j]))
            # Compute the final rotation angle: θ_j = 2π * (lambda1 * G_j + lambda2 * L_m)
            angle: float = 2 * np.pi * (self.lambda1 * global_component + self.lambda2 * local_sums[m_index])
            qml.RY(phi=angle, wires=[j])

        # Step 5: Establish ring entanglement using Controlled‑Z (CZ) gates between adjacent qubits.
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by connecting the last qubit with the first qubit.
        qml.CZ(wires=[self.n_qubits - 1, 0])
