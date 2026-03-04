import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Deterministic Single-Reuploading Star Feature Map (Trial 8 Revised)

    This feature map splits an 80-dimensional PCA-reduced input into 10 blocks of 8 features each,
    with each block encoded on one qubit. The encoding is performed in four sequential stages:

      1. U_R1(x): For each qubit, a block of 8 features is encoded using rotations whose order is
         deterministically chosen based on the qubit index mod 3. Specifically:
           - If q mod 3 == 0, use the repeating pattern [RX, RY, RZ].
           - If q mod 3 == 1, use [RY, RZ, RX].
           - If q mod 3 == 2, use [RZ, RX, RY].
         Each rotation angle is computed as: beta_q * 2π * x_feature, where beta_q is a fixed scaling factor.

      2. U_E(x): A star entanglement layer is applied, where a designated central qubit (here chosen as qubit 0)
         is entangled with all other qubits via CNOT gates.

      3. U_R2(x): A reuploading layer applies a uniform rotation order [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
         on each qubit. In this stage, each rotation angle is modified by adding an inter‐block mixing term.
         The mixing term for qubit q is computed as μ multiplied by the sum of the average values of the features
         in the preceding and following blocks (using cyclic boundary conditions). Formally:
           angle = beta'_q * 2π * ( x_feature + μ * (avg(prev_block) + avg(next_block)) )

      4. U_star(x): A final star entanglement layer (identical to U_E) is applied to further integrate global features.

    Prior to encoding, each block is normalized to zero mean and unit variance (if possible) to ensure balanced
    contributions from all feature blocks.
    """

    def __init__(self, n_qubits: int, beta_list: list = None, beta_prime_list: list = None, mu: float = 0.1) -> None:
        """
        Initialize the Deterministic Single-Reuploading Star Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): Scaling factors for the initial encoding layer U_R1 for each qubit.
                                        If None, defaults to 1.0 for every qubit.
            beta_prime_list (list, optional): Scaling factors for the reuploading layer U_R2 for each qubit.
                                              If None, defaults to 1.0 for every qubit.
            mu (float, optional): Fixed mixing parameter for the reuploading layer. Defaults to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Set scaling factors for U_R1
        if beta_list is None:
            self.beta_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have length equal to n_qubits")
            self.beta_list = beta_list

        # Set scaling factors for U_R2
        if beta_prime_list is None:
            self.beta_prime_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_prime_list) != n_qubits:
                raise ValueError("beta_prime_list must have length equal to n_qubits")
            self.beta_prime_list = beta_prime_list

        self.mu = mu

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Deterministic Single-Reuploading Star Feature Map (Trial 8 Revised).

        The circuit is built as follows:
          1. Pre-processing: The 80-dimensional input is divided into 10 blocks of 8 features. Each block is
             normalized to zero mean and unit variance (if possible).
          2. U_R1(x): Each qubit applies 8 rotations. The rotation order is determined by the qubit index:
             - If q mod 3 == 0: use the cycle [RX, RY, RZ].
             - If q mod 3 == 1: use the cycle [RY, RZ, RX].
             - If q mod 3 == 2: use the cycle [RZ, RX, RY].
             The rotation angle for each feature is: beta_list[q] * 2π * feature_value.
          3. U_E(x): A star entanglement layer using CNOT gates with the central qubit (qubit 0) as control and all
             other qubits as targets.
          4. U_R2(x): A reuploading layer applies a fixed rotation order [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
             on each qubit. Each rotation angle is computed as:
               beta_prime_list[q] * 2π * ( feature_value + μ * (avg(prev_block) + avg(next_block)) ),
             where avg(prev_block) and avg(next_block) are the average values of the features in the preceding and
             following blocks (using cyclic boundaries).
          5. U_star(x): A final star entanglement layer identical to U_E(x) is applied to promote global feature integration.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For 10 qubits, the expected shape is (80,).
        """
        total_features = self.n_qubits * 8
        
        # Ensure the input vector has the correct size by padding or truncating
        if x.shape[0] < total_features:
            x = np.pad(x, (0, total_features - x.shape[0]), mode='constant')
        elif x.shape[0] > total_features:
            x = x[:total_features]
        
        # ----- Pre-processing: Block Normalization -----
        # Normalize each block of 8 features to zero mean and unit variance
        x_norm = np.copy(x)
        for q in range(self.n_qubits):
            start = q * 8
            block = x_norm[start:start + 8]
            mean_val = np.mean(block)
            std_val = np.std(block)
            if std_val > 0:
                x_norm[start:start + 8] = (block - mean_val) / std_val
            else:
                x_norm[start:start + 8] = block - mean_val  # If std is zero, result is a zero vector
        
        # ----- U_R1: Initial Rotation Layer -----
        # For each qubit, determine the rotation order based on its index modulo 3 and apply 8 rotations
        for q in range(self.n_qubits):
            start = q * 8
            if q % 3 == 0:
                pattern = ['x', 'y', 'z']  # RX, RY, RZ repeating
            elif q % 3 == 1:
                pattern = ['y', 'z', 'x']  # RY, RZ, RX repeating
            else:
                pattern = ['z', 'x', 'y']  # RZ, RX, RY repeating
            
            for i in range(8):
                angle = self.beta_list[q] * 2 * np.pi * x_norm[start + i]
                axis = pattern[i % 3]
                if axis == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif axis == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif axis == 'z':
                    qml.RZ(phi=angle, wires=[q])
        
        # ----- U_E: Star Entanglement Layer -----
        # Use qubit 0 as the central qubit and entangle it with all other qubits
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
        
        # ----- U_R2: Reuploading Layer -----
        # Fixed rotation order for U_R2: [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
        fixed_pattern = ['z', 'y', 'x', 'z', 'y', 'x', 'z', 'y']
        for q in range(self.n_qubits):
            start = q * 8
            # Compute the averages from the preceding and following blocks (cyclic indexing)
            prev_idx = (q - 1) % self.n_qubits
            next_idx = (q + 1) % self.n_qubits
            prev_avg = np.mean(x_norm[prev_idx * 8: prev_idx * 8 + 8])
            next_avg = np.mean(x_norm[next_idx * 8: next_idx * 8 + 8])
            mixing_term = prev_avg + next_avg
            
            for i in range(8):
                angle = self.beta_prime_list[q] * 2 * np.pi * (x_norm[start + i] + self.mu * mixing_term)
                axis = fixed_pattern[i]
                if axis == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif axis == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif axis == 'z':
                    qml.RZ(phi=angle, wires=[q])
        
        # ----- U_star: Final Star Entanglement Layer -----
        # Repeat the star entanglement using qubit 0 as the central node
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
