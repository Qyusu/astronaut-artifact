import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Double-Reuploading Ring-Star Feature Map (Trial 9)

    This feature map partitions an 80-dimensional PCA-reduced input into 10 blocks of 8 features,
    each encoded on one qubit. The encoding proceeds in the following stages:
      1. U_R1(x): Initial encoding layer where each qubit undergoes 8 rotations with fixed order
         [RX, RY, RZ, RX, RY, RZ, RX, RY]. The rotation angles are computed as:
            beta_q * 2π * x_i
      2. U_E: A hybrid entanglement layer. First, a ring entanglement is applied via sequential
         CNOT gates in a cyclic manner (0→1, 1→2, ..., 8→9, 9→0). Then, a star entanglement is
         added by connecting the designated central qubit (qubit 0) to all other qubits.
      3. U_R2(x): The first reuploading layer applies 8 rotations per qubit in the fixed order
         [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]. Each rotation angle incorporates a mixing term:
            beta_prime_q * 2π * ( x_i + λ * (x_prev + x_next) ),
         where the mixing uses the first feature from the previous and next blocks (cyclically).
      4. A fixed phase-shift is applied on every qubit to enhance phase diversity.
      5. U_R3(x): The second reuploading layer applies 8 rotations per qubit with order
         [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z] and angles computed as:
            beta_double_q * 2π * x_i

    The complete unitary is given by:
       U(x) = U_R3(x) · (PhaseShift) · U_R2(x) · U_E · U_R1(x)
    and the kernel is defined via the overlap between U(x) acting on |0>.
    """

    def __init__(self, n_qubits: int, 
                 beta_list: list = None, 
                 beta_prime_list: list = None, 
                 beta_double_list: list = None, 
                 lam: float = 0.1, 
                 phase_shift: float = 0.1) -> None:
        """
        Initialize the Double-Reuploading Ring-Star Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): Scaling factors for U_R1 for each qubit. Defaults to 1.0 for each qubit.
            beta_prime_list (list, optional): Scaling factors for U_R2 for each qubit. Defaults to 1.0 for each qubit.
            beta_double_list (list, optional): Scaling factors for U_R3 for each qubit. Defaults to 1.0 for each qubit.
            lam (float, optional): Mixing coefficient (λ) for U_R2. Defaults to 0.1.
            phase_shift (float, optional): Fixed phase shift to apply between U_R2 and U_R3. Defaults to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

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

        self.lam = lam
        self.phase_shift = phase_shift

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Double-Reuploading Ring-Star Feature Map (Trial 9).

        The circuit execution proceeds as follows:
          1. U_R1(x): For each qubit, apply 8 rotations in the fixed order:
                [RX, RY, RZ, RX, RY, RZ, RX, RY]
             with angle = beta_list[q] * 2π * x_block[i].
          2. U_E: Apply a hybrid entanglement layer comprising:
             - A ring entanglement: sequential CNOTs on qubits 0→1, 1→2, …, 8→9, and closing with 9→0.
             - A star entanglement: CNOTs from the central qubit (qubit 0) to all others.
          3. U_R2(x): For each qubit, apply 8 rotations in the order:
                [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
             with angle = beta_prime_list[q] * 2π * ( x_block[i] + lam * (m_prev + m_next) ),
             where m_prev and m_next are the first features of the previous and next qubit blocks (cyclic).
          4. Apply a fixed phase-shift gate on each qubit with angle = phase_shift.
          5. U_R3(x): For each qubit, apply 8 rotations in the order:
                [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
             with angle = beta_double_list[q] * 2π * x_block[i].

        Args:
            x (np.ndarray): Input vector of length n_qubits*8 (e.g., 80 for 10 qubits).
        """
        total_features = self.n_qubits * 8
        
        # Ensure the input has the correct size by padding or truncating
        if x.shape[0] < total_features:
            x = np.pad(x, (0, total_features - x.shape[0]), mode='constant')
        elif x.shape[0] > total_features:
            x = x[:total_features]

        # ----- U_R1: Initial Encoding Layer -----
        # Fixed rotation pattern for U_R1: [RX, RY, RZ, RX, RY, RZ, RX, RY]
        pattern_ur1 = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']
        for q in range(self.n_qubits):
            start = 8 * q
            for i in range(8):
                angle = self.beta_list[q] * 2 * np.pi * x[start + i]
                rotation = pattern_ur1[i]
                if rotation == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif rotation == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif rotation == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- U_E: Hybrid Entanglement Layer -----
        # First: Ring entanglement (cyclic CNOT chain)
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Second: Star entanglement (central qubit 0 to all others)
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])

        # ----- U_R2: First Reuploading Layer -----
        # Fixed rotation pattern for U_R2: [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
        pattern_ur2 = ['z', 'x', 'y', 'z', 'x', 'y', 'z', 'x']
        for q in range(self.n_qubits):
            start = 8 * q
            # Mixing term computed from the first feature of the previous and next blocks (cyclic indexing)
            prev_q = (q - 1) % self.n_qubits
            next_q = (q + 1) % self.n_qubits
            mix = self.lam * (x[8 * prev_q] + x[8 * next_q])
            for i in range(8):
                angle = self.beta_prime_list[q] * 2 * np.pi * (x[start + i] + mix)
                rotation = pattern_ur2[i]
                if rotation == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif rotation == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif rotation == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- Additional Fixed Phase-Shift -----
        # Apply a phase shift on every qubit to enhance diversity of the embedding
        for q in range(self.n_qubits):
            qml.PhaseShift(phi=self.phase_shift, wires=[q])

        # ----- U_R3: Second Reuploading Layer -----
        # Fixed rotation pattern for U_R3: [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
        pattern_ur3 = ['y', 'z', 'x', 'y', 'z', 'x', 'y', 'z']
        for q in range(self.n_qubits):
            start = 8 * q
            for i in range(8):
                angle = self.beta_double_list[q] * 2 * np.pi * x[start + i]
                rotation = pattern_ur3[i]
                if rotation == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif rotation == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif rotation == 'z':
                    qml.RZ(phi=angle, wires=[q])
