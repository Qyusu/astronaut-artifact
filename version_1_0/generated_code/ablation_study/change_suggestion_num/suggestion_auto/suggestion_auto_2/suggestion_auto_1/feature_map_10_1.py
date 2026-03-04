import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Single-Reuploading Ring Feature Map (Trial 10)

    This feature map implements the following procedure on an 80-dimensional input (assumed to be
    PCA-reduced into 10 non-overlapping blocks of 8 features each):
      1. U_R1(x): Initial encoding. Each qubit (one block per qubit) undergoes 8 rotations in a fixed
         order: [RX, RY, RZ, RX, RY, RZ, RX, RY]. The rotation angle for the i-th rotation on qubit q is computed as:
             beta_q * 2π * x[8*q + i]
         where beta_q is a qubit-specific scaling factor determined offline.

      2. U_E: Ring entanglement layer. A cyclic series of CNOT gates creates a ring connectivity among the qubits.
         Specifically, CNOT gates are applied sequentially from qubit 0 to qubit 1, qubit 1 to qubit 2, …, qubit 8 to qubit 9,
         and finally from qubit 9 back to qubit 0.

      3. U_R2(x): Single reuploading layer. Each qubit undergoes another 8 rotations in the order:
                [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y].
         For qubit q, the rotation angles are given by:
                beta'_q * 2π * ( x[8*q + i] + λ * m_q )
         where m_q is an inter-block mixing term computed from the first feature of the preceding block, i.e.,
                m_q = x[8*((q - 1) mod n_qubits)]
         and β'_q and λ are offline-calibrated parameters.

    The overall circuit realized is U(x) = U_R2(x) · U_E · U_R1(x), which is designed to capture both local and global correlations
    via a combination of feature reuploading and cyclic entanglement.

    Note: Although the design is independent of the number of qubits, the input here is configured for 10 qubits (80 features).
    """

    def __init__(self, n_qubits: int, 
                 beta_list: list = None, 
                 beta_prime_list: list = None, 
                 lam: float = 0.1) -> None:
        """
        Initialize the Optimized Single-Reuploading Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): List of scaling factors for the initial encoding U_R1 for each qubit.
                                        Defaults to 1.0 for each qubit.
            beta_prime_list (list, optional): List of scaling factors for the reuploading layer U_R2 for each qubit.
                                              Defaults to 1.0 for each qubit.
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

        self.lam: float = lam

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Optimized Single-Reuploading Ring Feature Map (Trial 10).

        The circuit is constructed as follows:
          1. U_R1(x): For each qubit, apply 8 rotations in the fixed order [RX, RY, RZ, RX, RY, RZ, RX, RY]
             with angles computed as:
               angle = beta_list[q] * 2π * x[8*q + i]
          2. U_E: Establish ring entanglement with cyclic CNOT gates:
               For q = 0, ..., n_qubits-2: apply CNOT from qubit q to qubit q+1, and then a final CNOT from qubit n_qubits-1 to qubit 0.
          3. U_R2(x): For each qubit, apply 8 rotations in the order [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
             with angles computed as:
               angle = beta_prime_list[q] * 2π * ( x[8*q + i] + lam * x[8*((q-1) mod n_qubits)] )
             Here, the mixing term uses the first feature of the preceding block (with cyclic indexing).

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

        # ----- U_E: Ring Entanglement Layer -----
        # Apply CNOT gates in a cyclic manner: from qubit 0 to 1, 1 to 2, ..., n_qubits-2 to n_qubits-1,
        # and finally from qubit n_qubits-1 back to qubit 0 to close the ring.
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # ----- U_R2: Reuploading Layer -----
        # Rotation pattern for U_R2: [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
        pattern_ur2 = ['z', 'y', 'x', 'z', 'y', 'x', 'z', 'y']
        for q in range(self.n_qubits):
            start = 8 * q
            # Compute the mixing term based on the first feature of the previous block (cyclic)
            mix = self.lam * x[8 * ((q - 1) % self.n_qubits)]
            for i in range(8):
                angle = self.beta_prime_list[q] * 2 * np.pi * (x[start + i] + mix)
                if pattern_ur2[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif pattern_ur2[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif pattern_ur2[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])
