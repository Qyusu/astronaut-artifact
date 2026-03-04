import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Global-Local Encoding with Calibrated Rotation and Ring Entanglement feature map.

    This feature map embeds an 80-dimensional input into n_qubits (recommended 10) via a hybrid strategy combining global and local feature extractors.
    
    Global Stage:
      A fixed 10×80 projection matrix F with elements F_{ji} = p_i / (Σ_{k=1}^{80} p_k) is used to compute a global contribution for each qubit j:
          G_j = Σ_{i=1}^{80} F_{ji} x_i

    Local Stage:
      The 80-dimensional input is partitioned uniformly into 4 blocks of 20 features. For each feature x_i, a scaling factor α_i is computed as
      α_i = p_i / (Σ_{k=1}^{80} p_k), where p_i represents the PCA explained variance for feature i.
      Each block b produces a local sum:
          L_b = Σ_{i=20*b}^{20*b+19} α_i x_i
      A predetermined 10×4 assignment matrix C maps these 4 block sums to each qubit j as:
          L_j = Σ_{b=0}^{3} C_{jb} L_b
      In this implementation, we assign each qubit to one of the 4 blocks using a one-hot encoding based on j mod 4.

    Rotation:
      A calibrated rotation is applied on each qubit j with the angle defined as:
          θ_j = 2π · λ · (G_j + L_j)
      where λ is a fixed calibration constant (default 1.0).

    Entanglement:
      A ring entanglement is applied using Controlled-Z (CZ) gates between adjacent qubits in a closed loop.

    Args:
        n_qubits (int): Number of qubits in the circuit (recommended 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of the input data (must be 80).
        calibration (float): Calibration constant λ for scaling the rotation angles (default is 1.0).
        explained_variances (np.ndarray, optional): 1D array of PCA explained variances with shape (total_features,).
            If not provided, a default linearly spaced array is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, calibration: float = 1.0, explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.calibration: float = calibration

        # Ensure the input has 80 features as required by this feature map
        if total_features != 80:
            raise ValueError(f"total_features must be 80 for this feature map, got {total_features}.")

        # Set PCA explained variances; if not provided, use a default array linearly spaced between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Compute normalized scaling factors α_i for each feature
        total_variance: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_variance

        # Create the global projection matrix F of shape (n_qubits, total_features)
        # Each element F_{ji} = p_i / (sum_{k=1}^{80} p_k) = α_i
        self.F: np.ndarray = np.tile(self.alpha, (n_qubits, 1))

        # Create the assignment matrix C of shape (n_qubits, 4) for local block contributions
        # Here, we use a simple one-hot mapping: each qubit j gets assigned the block corresponding to j mod 4
        self.C: np.ndarray = np.zeros((n_qubits, 4))
        for j in range(n_qubits):
            block_index: int = j % 4
            self.C[j, block_index] = 1.0

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Global-Local Encoding with Calibrated Rotation and Ring Entanglement feature map.

        The circuit executes the following steps:
          1. Apply Hadamard gates to all qubits to prepare them in an equal superposition.
          2. Compute the global contribution for each qubit:
                G_j = Σ_{i=1}^{80} F_{ji} x_i
          3. Partition the input into 4 blocks (each of 20 features) and compute local block sums:
                L_b = Σ_{i=20*b}^{20*b+19} α_i x_i, for b = 0, 1, 2, 3
          4. For each qubit, map the local contributions using the assignment matrix C:
                L_j = Σ_{b=0}^{3} C_{jb} L_b
          5. Compute the final rotation angle for each qubit j:
                θ_j = 2π · calibration · (G_j + L_j)
          6. Apply an R_y rotation of θ_j on qubit j.
          7. Implement a ring entanglement layer with Controlled-Z gates between adjacent qubits and between the last and the first qubit.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply Hadamard gates to all qubits to initialize them in an equal superposition state.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute global contributions G_j for each qubit using the projection matrix F.
        global_contributions = np.zeros(self.n_qubits)
        for j in range(self.n_qubits):
            global_contributions[j] = np.dot(self.F[j], x)

        # Step 3: Compute local block sums L_b for 4 blocks each containing 20 features.
        local_sums = np.zeros(4)
        block_size = self.total_features // 4  # Should be 20
        for b in range(4):
            start_index = b * block_size
            end_index = (b + 1) * block_size
            # Compute the local sum for block b using the scaling factors α_i
            local_sums[b] = np.dot(self.alpha[start_index:end_index], x[start_index:end_index])

        # Step 4 & 5: For each qubit, compute the local contribution using assignment matrix C and then determine the rotation angle.
        for j in range(self.n_qubits):
            local_contribution = np.dot(self.C[j], local_sums)
            total_contribution = global_contributions[j] + local_contribution
            angle = 2 * np.pi * self.calibration * total_contribution
            qml.RY(phi=angle, wires=[j])

        # Step 6: Apply ring entanglement using Controlled-Z (CZ) gates in a closed loop.
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Connect the last qubit with the first to complete the ring.
        qml.CZ(wires=[self.n_qubits - 1, 0])
