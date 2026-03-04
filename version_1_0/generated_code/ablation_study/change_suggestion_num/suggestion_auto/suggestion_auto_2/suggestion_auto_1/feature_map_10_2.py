import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Single-Reuploading Star Feature Map (Trial 10)

    This feature map implements the following encoding on an 80-dimensional input (partitioned into 10
    blocks of 8 features each):
      1. U_R1(x): Initial encoding layer. For each qubit, apply 8 rotations in the fixed order:
         [RX, RY, RZ, RX, RY, RZ, RX, RY]. The rotation angle for the i-th rotation on qubit q is computed as:
              angle = beta_list[q] * 2π * x[8*q + i]
         where beta_list contains qubit-specific scaling factors, determined offline.
      
      2. U_S(x): Star entanglement layer. A designated central qubit (here chosen as qubit 0) is
         entangled with all other qubits. This is implemented via CNOT gates with the central qubit as the control:
              for each qubit q (q = 1, ..., n_qubits-1): CNOT(control=0, target=q)
      
      3. U_R2(x): Single reuploading layer. For each qubit, apply another 8 rotations in the order:
         [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]. The rotation angle is computed by augmenting the
         original feature value with an inter-block mixing term. For qubit q, the angle for the i-th rotation is
              angle = beta_prime_list[q] * 2π * ( x[8*q + i] + lam * (first_feature_prev + first_feature_next) )
         where the mixing term is given by the sum of the first feature of the previous block and the first feature
         of the next block (with cyclic indexing), and beta_prime_list contains reuploading scaling factors, also
         determined offline, while lam is a fixed mixing coefficient.

    The complete unitary is given by U(x) = U_R2(x) · U_S(x) · U_R1(x).

    Note: Although the design is independent of the number of qubits, the input here is prepared for a 10-qubit
    simulator (with an 80-dimensional input vector).
    """

    def __init__(self, n_qubits: int, beta_list: list = None, beta_prime_list: list = None, lam: float = 0.1) -> None:
        """
        Initialize the Optimized Single-Reuploading Star Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): List of scaling factors for the initial encoding layer U_R1 for each qubit.
                                        Defaults to 1.0 for each qubit if not provided.
            beta_prime_list (list, optional): List of scaling factors for the reuploading layer U_R2 for each qubit.
                                              Defaults to 1.0 for each qubit if not provided.
            lam (float, optional): Mixing coefficient (λ) used in U_R2 to combine neighboring block features.
                                   Defaults to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set scaling factors for the first encoding layer U_R1
        if beta_list is None:
            self.beta_list = [1.0] * n_qubits
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have length equal to n_qubits")
            self.beta_list = beta_list

        # Set scaling factors for the reuploading layer U_R2
        if beta_prime_list is None:
            self.beta_prime_list = [1.0] * n_qubits
        else:
            if len(beta_prime_list) != n_qubits:
                raise ValueError("beta_prime_list must have length equal to n_qubits")
            self.beta_prime_list = beta_prime_list

        self.lam: float = lam

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Optimized Single-Reuploading Star Feature Map (Trial 10).

        The procedure is as follows:
          1. U_R1(x) - Initial encoding layer:
             For each qubit q, apply 8 rotations in the order:
               [RX, RY, RZ, RX, RY, RZ, RX, RY]
             with angles computed as:
               angle = beta_list[q] * 2π * x[8*q + i]
          
          2. U_S(x) - Star entanglement layer:
             Use qubit 0 as the central qubit to form entanglement with all other qubits via CNOT gates:
               for each qubit q from 1 to n_qubits-1: CNOT(control=0, target=q)
          
          3. U_R2(x) - Reuploading layer:
             For each qubit q, apply 8 rotations in the order:
               [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
             with angles computed as:
               angle = beta_prime_list[q] * 2π * ( x[8*q + i] + lam * ( x[8*((q-1) % n_qubits)] + x[8*((q+1) % n_qubits)] ) )
             Here, x[8*((q-1) % n_qubits)] and x[8*((q+1) % n_qubits)] are used as the first feature of the previous and
             next block respectively (using cyclic indexing).

        Args:
            x (np.ndarray): Input data, expected to have shape (n_qubits*8,). For a 10-qubit system, this is (80,).
        """
        total_features = self.n_qubits * 8

        # Ensure the input vector has the required length by padding with zeros or truncating if necessary
        if x.shape[0] < total_features:
            x = np.pad(x, (0, total_features - x.shape[0]), mode='constant')
        elif x.shape[0] > total_features:
            x = x[:total_features]

        # ----- U_R1: Initial Encoding Layer -----
        # Rotation pattern for U_R1: [RX, RY, RZ, RX, RY, RZ, RX, RY]
        pattern_ur1 = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']
        for q in range(self.n_qubits):
            block_start = 8 * q
            for i in range(8):
                angle = self.beta_list[q] * 2 * np.pi * x[block_start + i]
                if pattern_ur1[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif pattern_ur1[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif pattern_ur1[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- U_S: Star Entanglement Layer -----
        # Choose qubit 0 as the central qubit
        # Entangle qubit 0 with all other qubits via CNOT gates
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])

        # ----- U_R2: Reuploading Layer -----
        # Rotation pattern for U_R2: [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
        pattern_ur2 = ['z', 'y', 'x', 'z', 'y', 'x', 'z', 'y']
        for q in range(self.n_qubits):
            block_start = 8 * q
            # Compute the mixing term using the first feature of the previous and next block (cyclic indexing)
            prev_feature = x[8 * ((q - 1) % self.n_qubits)]
            next_feature = x[8 * ((q + 1) % self.n_qubits)]
            mix = self.lam * (prev_feature + next_feature)
            for i in range(8):
                angle = self.beta_prime_list[q] * 2 * np.pi * (x[block_start + i] + mix)
                if pattern_ur2[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif pattern_ur2[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif pattern_ur2[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])
