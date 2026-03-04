import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Interleaved Reuploading with Global Star Entanglement Feature Map (Trial 9)

    This feature map implements the following steps:
      1. U_R1(x): Initial encoding layer. The 80-dimensional input is divided into 10 non-overlapping
         blocks of 8 features. Each qubit (one block per qubit) performs 8 rotations in the fixed order:
             [RX, RY, RZ, RX, RY, RZ, RX, RY]
         with rotation angles computed as:
             beta_q * 2π * x_{8*q + i}
         for i = 0,...,7 (0-indexed).

      2. U_R2(x): First reuploading layer. For each qubit, 8 rotations are applied in the order:
             [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
         with modified rotation angles given by:
             beta'_q * 2π * ( x_{8*q + i} + λ * ( x_{8*((q-1) mod n_qubits)} + x_{8*((q+1) mod n_qubits)} ) )
         where the mixing term uses the first feature from the previous and next blocks (cyclically).

      3. U_star: Global star entanglement layer. A central qubit (qubit 0 in 0-indexing, corresponding to qubit 1 in 1-indexing)
         is connected to all other qubits via CNOT gates:
             For each target qubit in {1, ..., n_qubits-1}, apply CNOT with control qubit 0.

      4. U_R3(x): Second reuploading layer. For each qubit, 8 rotations are applied in the order:
             [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
         with rotation angles computed as:
             beta''_q * 2π * x_{8*q + i}

    The overall unitary is defined as:
       U(x) = U_R3(x) · U_star · U_R2(x) · U_R1(x)
    and the kernel is given by the overlap of these encodings.
    
    Note: The design in principle does not depend on the number of qubits, but here it is executed
          on a 10-qubit simulator, so the input vector x is expected to have 80 elements.
    """

    def __init__(self, n_qubits: int, 
                 beta_list: list = None, 
                 beta_prime_list: list = None, 
                 beta_double_list: list = None, 
                 lam: float = 0.1) -> None:
        """
        Initialize the Interleaved Reuploading with Global Star Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): Scaling factors for U_R1 for each qubit. Defaults to 1.0 for each qubit.
            beta_prime_list (list, optional): Scaling factors for U_R2 for each qubit. Defaults to 1.0 for each qubit.
            beta_double_list (list, optional): Scaling factors for U_R3 for each qubit. Defaults to 1.0 for each qubit.
            lam (float, optional): Mixing coefficient (λ) used in U_R2. Defaults to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set scaling factors for U_R1
        if beta_list is None:
            self.beta_list = [1.0] * n_qubits
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have length equal to n_qubits")
            self.beta_list = beta_list

        # Set scaling factors for U_R2
        if beta_prime_list is None:
            self.beta_prime_list = [1.0] * n_qubits
        else:
            if len(beta_prime_list) != n_qubits:
                raise ValueError("beta_prime_list must have length equal to n_qubits")
            self.beta_prime_list = beta_prime_list

        # Set scaling factors for U_R3
        if beta_double_list is None:
            self.beta_double_list = [1.0] * n_qubits
        else:
            if len(beta_double_list) != n_qubits:
                raise ValueError("beta_double_list must have length equal to n_qubits")
            self.beta_double_list = beta_double_list

        self.lam: float = lam

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Interleaved Reuploading with Global Star Entanglement Feature Map (Trial 9).

        The circuit is constructed as follows:
          1. U_R1(x): For each qubit, apply 8 rotations in the fixed order:
                [RX, RY, RZ, RX, RY, RZ, RX, RY]
             with angle = beta_list[q] * 2π * x_block[i].
          2. U_R2(x): For each qubit, apply 8 rotations in the order:
                [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
             with angle = beta_prime_list[q] * 2π * ( x_block[i] + lam * (x_prev + x_next) ),
             where x_prev and x_next represent the first feature of the previous and next blocks, respectively (cyclic).
          3. U_star: Apply a global star entanglement by performing CNOT gates from the central qubit
             (qubit 0 in 0-indexing) to all other qubits.
          4. U_R3(x): For each qubit, apply 8 rotations in the order:
                [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
             with angle = beta_double_list[q] * 2π * x_block[i].

        Args:
            x (np.ndarray): Input data of shape (n_qubits*8,). For a 10-qubit system, x should have 80 elements.
        """
        total_features = self.n_qubits * 8
        
        # Ensure the input vector has the required length by padding or truncating
        if x.shape[0] < total_features:
            x = np.pad(x, (0, total_features - x.shape[0]), mode='constant')
        elif x.shape[0] > total_features:
            x = x[:total_features]

        # ----- U_R1: Initial Encoding Layer -----
        # Rotation pattern for U_R1: [RX, RY, RZ, RX, RY, RZ, RX, RY]
        pattern_ur1 = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']
        for q in range(self.n_qubits):
            start = 8 * q
            for i in range(8):
                angle = self.beta_list[q] * 2 * np.pi * x[start + i]
                if pattern_ur1[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif pattern_ur1[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif pattern_ur1[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- U_R2: First Reuploading Layer -----
        # Rotation pattern for U_R2: [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
        pattern_ur2 = ['z', 'x', 'y', 'z', 'x', 'y', 'z', 'x']
        for q in range(self.n_qubits):
            start = 8 * q
            # Compute mixing term from the first feature of the previous and next blocks (cyclic)
            prev_block = (q - 1) % self.n_qubits
            next_block = (q + 1) % self.n_qubits
            mix = self.lam * (x[8 * prev_block] + x[8 * next_block])
            for i in range(8):
                angle = self.beta_prime_list[q] * 2 * np.pi * (x[start + i] + mix)
                if pattern_ur2[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif pattern_ur2[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif pattern_ur2[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- U_star: Global Star Entanglement Layer -----
        # Central qubit is qubit 0; connect it to all other qubits via CNOT gates
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])

        # ----- U_R3: Second Reuploading Layer -----
        # Rotation pattern for U_R3: [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
        pattern_ur3 = ['y', 'z', 'x', 'y', 'z', 'x', 'y', 'z']
        for q in range(self.n_qubits):
            start = 8 * q
            for i in range(8):
                angle = self.beta_double_list[q] * 2 * np.pi * x[start + i]
                if pattern_ur3[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif pattern_ur3[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif pattern_ur3[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])
