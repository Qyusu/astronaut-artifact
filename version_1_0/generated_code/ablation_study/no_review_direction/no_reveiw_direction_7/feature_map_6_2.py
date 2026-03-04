import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Segmented Global Projection with Dual-Phase Calibrated Rotation and Ring Entanglement feature map.

    This feature map encodes an 80-dimensional classical input into a quantum circuit using 10 qubits.
    It combines a global projection and a segmented local projection using non-trainable parameters derived from PCA explained variances.
    
    Global Stage:
      A fixed 10×80 projection matrix F is constructed where each element is defined as:
          F_{ji} = p_i / (Σ_{k=1}^{80} p_k)
      for i = 1, …, 80 and j = 1, …, 10 (with p_i representing the explained variance of feature i).
      The global contribution for qubit j is computed as:
          G_j = Σ_{i=1}^{80} F_{ji} x_i

    Local Stage:
      The 80-dimensional input is divided uniformly into 8 blocks of 10 features each. For each block b (b=1,...,8), a local sum
          L_b = Σ_{i=10(b-1)+1}^{10b} α_i x_i
      is computed using the normalized scaling factors α_i (derived from p_i).
      A predetermined 10×8 assignment matrix L is used to combine the 8 local block contributions into a qubit-specific local term:
          L_j = Σ_{b=1}^{8} L_{jb} L_b
      In this implementation, we assign each qubit to a block in a cyclic manner, i.e., qubit j is linked to block (j mod 8).

    Rotation and Entanglement:
      The final rotation angle for qubit j is computed as:
          θ_j = 2π[ λ₁·G_j + λ₂·L_j ]
      where λ₁ and λ₂ are calibration constants (default to 1.0).
      After applying a Hadamard layer to all qubits, an R_y rotation is applied to each qubit with the angle θ_j.
      Finally, a ring entanglement is established using Controlled-Z (CZ) gates between adjacent qubits, with an extra CZ connecting the
      last and the first qubit, forming a closed loop.

    Args:
        n_qubits (int): Number of qubits in the circuit (should be 10 for the 10-qubit simulator).
        total_features (int): Dimensionality of the input data (must be 80).
        lam1 (float): Calibration constant λ₁ for the global contribution (default 1.0).
        lam2 (float): Calibration constant λ₂ for the local contribution (default 1.0).
        explained_variances (np.ndarray, optional): A 1D array of PCA explained variances with shape (total_features,).
            If not provided, a default array linearly spaced between 0.1 and 1.0 is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, lam1: float = 1.0, lam2: float = 1.0, explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.lam1: float = lam1
        self.lam2: float = lam2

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

        # Global projection matrix F of shape (n_qubits, total_features) where F_{ji} = α_i
        self.F: np.ndarray = np.tile(self.alpha, (n_qubits, 1))

        # Assignment matrix L for local contributions of shape (n_qubits, 8). 
        # Use a cyclic one-hot assignment: qubit j is assigned to block index (j mod 8).
        self.L: np.ndarray = np.zeros((n_qubits, 8))
        for j in range(n_qubits):
            block_index: int = j % 8
            self.L[j, block_index] = 1.0

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Segmented Global Projection with Dual-Phase Calibrated Rotation and Ring Entanglement.

        Steps:
          1. Apply Hadamard gates to all qubits for equal superposition initialization.
          2. Compute global contributions for each qubit:
                 G_j = Σ_{i=1}^{80} F_{ji} x_i
          3. Partition input x into 8 blocks (each of 10 features) and compute local block sums:
                 L_b = Σ_{i=10*b}^{10*b+9} α_i x_i for b = 0,...,7
          4. Aggregate the local contributions for each qubit using the assignment matrix L:
                 L_j = Σ_{b=0}^{7} L_{jb} L_b
          5. Compute the rotation angle for each qubit:
                 θ_j = 2π [ lam1 * G_j + lam2 * L_j ]
          6. Apply an R_y rotation on each qubit with the computed angle.
          7. Entangle qubits using a ring of Controlled-Z (CZ) gates, connecting qubits 0-1, 1-2, …, n_qubits-2 to n_qubits-1,
             and connecting the last qubit to the first.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply Hadamard gates to all qubits to create an equal superposition state.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute global contributions G_j for each qubit.
        global_contributions = np.zeros(self.n_qubits)
        for j in range(self.n_qubits):
            global_contributions[j] = np.dot(self.F[j], x)

        # Step 3: Compute local block sums L_b for 8 blocks, each containing 10 features.
        block_size: int = self.total_features // 8  # 80/8 = 10
        local_sums = np.zeros(8)
        for b in range(8):
            start_index: int = b * block_size
            end_index: int = (b + 1) * block_size
            local_sums[b] = np.dot(self.alpha[start_index:end_index], x[start_index:end_index])

        # Step 4 and 5: For each qubit, compute the qubit-specific local contribution and its rotation angle.
        for j in range(self.n_qubits):
            local_contribution: float = np.dot(self.L[j], local_sums)
            total_contribution: float = self.lam1 * global_contributions[j] + self.lam2 * local_contribution
            angle: float = 2 * np.pi * total_contribution
            qml.RY(phi=angle, wires=[j])

        # Step 6: Create ring entanglement using Controlled-Z (CZ) gates between adjacent qubits.
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by entangling the last qubit with the first.
        qml.CZ(wires=[self.n_qubits - 1, 0])
