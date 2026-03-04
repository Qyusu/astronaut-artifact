import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Unified Global-Local Projection with 5-Block Segmentation and Singular Calibration feature map.

    This feature map encodes an 80-dimensional classical input into a quantum circuit using qubits (typically 10).

    The circuit implementation involves two parallel steps:
    1. Global Component:
       A fixed projection matrix F of dimensions (n_qubits x 80) is defined such that
           F_{ji} = p_i / (Σ_{k=1}^{80} p_k),
       where p_i are the PCA explained variances for each feature i. For each qubit j,
           G_j = Σ_{i=1}^{80} F_{ji} x_i
       is computed. Note that in this construction F_{ji} does not depend on j, hence G_j is
       identical for all qubits.
    
    2. Local Component:
       The 80 features are uniformly segmented into 5 blocks (each block contains 16 features).
       For block m (m = 0,...,4), the local sum is computed as:
           L_m = Σ_{i=16*m}^{16*m+15} α_i x_i,
       where each feature i is weighted by a scaling factor α_i (derived from PCA normalization).
       Qubits are grouped into 5 pairs (i.e. 10 qubits grouped as 5 groups of 2 qubits).
       An assignment matrix A of shape (n_qubits, 5) is defined such that A_{jm} = 1 if qubit j belongs to block m
       (i.e. if j is in the m-th qubit pair) and 0 otherwise.

    Finally, for each qubit j belonging to block m, the rotation angle is computed as:
         θ_j = 2π · λ · (G_j + L_m),
    where λ is a calibration constant.

    Circuit Structure:
      - Apply a Hadamard gate to each qubit to initialize an equal superposition state.
      - Apply a qubit-specific R_y rotation with the computed angle θ_j.
      - Entangle the qubits in a ring configuration using Controlled-Z (CZ) gates between adjacent qubits,
        with an extra CZ connecting the last qubit to the first.

    Args:
        n_qubits (int): Number of qubits in the circuit (recommended 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of the input data (must be 80).
        lam (float): Calibration constant λ for scaling the rotation angles (default 1.0).
        explained_variances (np.ndarray, optional): A 1D array of PCA explained variances with shape (total_features,).
            If not provided, a default linearly spaced array between 0.1 and 1.0 is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, lam: float = 1.0, explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.lam: float = lam

        if total_features != 80:
            raise ValueError(f"total_features must be 80 for this feature map, got {total_features}.")

        # Set explained variances (p_i). If not provided, use a default linearly spaced array between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Compute normalized scaling factors α_i based on the explained variances
        total_variance: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_variance

        # Global projection matrix F of shape (n_qubits, total_features) where each element F_{ji} is defined as α_i
        self.F: np.ndarray = np.tile(self.alpha, (n_qubits, 1))

        # Local segmentation: Partition the 80 features into 5 blocks (each block with 16 features)
        self.num_blocks: int = 5
        self.block_size: int = self.total_features // self.num_blocks  # 80/5 = 16

        # Assignment matrix A for local contributions of shape (n_qubits, num_blocks).
        # Qubits are grouped into equal groups. For a 10-qubit system, group them into 5 pairs.
        # For generality, we compute the group size as n_qubits // num_blocks
        group_size: int = self.n_qubits // self.num_blocks
        self.A: np.ndarray = np.zeros((self.n_qubits, self.num_blocks))
        for j in range(self.n_qubits):
            block_index: int = j // group_size
            if block_index >= self.num_blocks:
                block_index = self.num_blocks - 1
            self.A[j, block_index] = 1.0

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Unified Global-Local Projection with 5-Block Segmentation and Singular Calibration.

        Steps:
          1. Apply Hadamard gates to all qubits to create an equal superposition state.
          2. Compute the global component for each qubit using the projection matrix F:
                   G_j = Σ_{i=1}^{80} F_{ji} x_i
          3. Segment the input x into 5 blocks (each of 16 features) and compute local sums for each block:
                   L_m = Σ_{i=16*m}^{16*m+15} α_i x_i   for m = 0,...,4
          4. For each qubit j, determine its assigned block m (using the assignment matrix A) and compute the final rotation angle:
                   θ_j = 2π · lam · (G_j + L_m)
          5. Apply an R_y rotation on each qubit with the computed angle.
          6. Establish ring entanglement using a sequence of Controlled‑Z (CZ) gates connecting adjacent qubits, with the last qubit
             connected back to the first to complete the ring.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply a Hadamard gate to each qubit for equal superposition initialization.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute global component G_j for each qubit.
        # Since F[j] = alpha for all j, the global sum is the same for each qubit.
        global_component: float = np.dot(self.alpha, x)

        # Step 3: Compute local block sums L_m for 5 blocks.
        local_sums = np.zeros(self.num_blocks)
        for m in range(self.num_blocks):
            start_index: int = m * self.block_size
            end_index: int = (m + 1) * self.block_size
            local_sums[m] = np.dot(self.alpha[start_index:end_index], x[start_index:end_index])

        # Step 4: For each qubit, assign the corresponding local block and compute the rotation angle.
        for j in range(self.n_qubits):
            # Determine the block m for qubit j from the assignment matrix A
            m_index: int = int(np.argmax(self.A[j]))
            # Compute the final rotation angle: θ_j = 2π · lam · (G_j + L_m)
            angle: float = 2 * np.pi * self.lam * (global_component + local_sums[m_index])
            qml.RY(phi=angle, wires=[j])

        # Step 5: Create ring entanglement using Controlled-Z (CZ) gates between adjacent qubits.
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by entangling the last qubit with the first.
        qml.CZ(wires=[self.n_qubits - 1, 0])
