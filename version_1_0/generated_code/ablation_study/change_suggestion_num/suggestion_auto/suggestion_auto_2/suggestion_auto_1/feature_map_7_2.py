import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Deterministic Multi-Rotation Symmetry-Breaking with All-to-All Mixer (Trial 7)

    In this design, the 80-dimensional PCA-reduced input is divided into 10 non-overlapping blocks,
    each allocated to a separate qubit. The initial encoding (U_R1) applies per-qubit rotations in a
    deterministic order based on the qubit index modulo 3. Specifically, the rotation order P(q,i) is:
      - For q mod 3 == 0: RX, RY, RZ (repeating)
      - For q mod 3 == 1: RY, RZ, RX (repeating)
      - For q mod 3 == 2: RZ, RX, RY (repeating)
    Each rotation angle is computed as:
         beta_q * 2 * pi * ( x_local + lambda_prev * x_prev + lambda_next * x_next )
    where x_local is the current feature from the block, and x_prev and x_next are the first features
    of the previous and next blocks (using cyclic boundary conditions).

    A ladder entanglement layer (U_E) with cyclic connection is then applied, followed by a common
    reuploading layer (U_R2) that re-encodes each qubit with the fixed rotation order
        [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y],
    using rotation angles gamma * 2 * pi * (the corresponding feature).

    Finally, an all-to-all entanglement layer (U_all) is enacted via CNOT gates between every pair of qubits.

    The overall circuit follows the sequence:
      U_total = U_all * U_R2(x) * U_E(x) * U_R1(x).
    All parameters (beta, lambda_prev, lambda_next, gamma) are fixed and non-trainable.
    """

    def __init__(self,
                 n_qubits: int,
                 beta_list: list = None,
                 lambda_prev: float = 0.5,
                 lambda_next: float = 0.5,
                 gamma: float = 1.0) -> None:
        """
        Initialize the Deterministic Multi-Rotation Symmetry-Breaking with All-to-All Mixer feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): Scaling factors for the initial encoding layer U_R1 for each qubit.
                                        If None, defaults to 1.0 for every qubit.
            lambda_prev (float, optional): Mixing coefficient for the previous block's first feature. Defaults to 0.5.
            lambda_next (float, optional): Mixing coefficient for the next block's first feature. Defaults to 0.5.
            gamma (float, optional): Scaling factor for the reuploading layer U_R2. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set scaling factors for U_R1
        if beta_list is None:
            self.beta_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have length equal to n_qubits")
            self.beta_list = beta_list

        self.lambda_prev: float = lambda_prev
        self.lambda_next: float = lambda_next
        self.gamma: float = gamma

        # Pre-define fixed rotation order for U_R2 layer (common reuploading layer)
        # The order is: [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
        self.rotation_order_R2 = ['z', 'y', 'x', 'z', 'y', 'x', 'z', 'y']

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Deterministic Multi-Rotation Symmetry-Breaking with All-to-All Mixer (Trial 7).

        The circuit is constructed as follows:
          1. U_R1(x): For each qubit, apply 8 sequential rotations with a qubit-specific rotation order
             (determined by the qubit index modulo 3) and with angles computed as
                   beta_q * 2 * pi * ( x_local + lambda_prev * x_prev + lambda_next * x_next ).
          2. U_E(x): Ladder entanglement layer via sequential CNOT gates and a cyclic connection.
          3. U_R2(x): Common reuploading layer where each qubit is rotated using the fixed order
             [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y] with angles gamma * 2 * pi * x_local.
          4. U_all: All-to-all entanglement via CNOT gates between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8  # 10 qubits * 8 features per qubit = 80 features

        # Ensure input dimension is as expected; pad with zeros or truncate if necessary
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]

        # ----- Layer 1: U_R1 - Initial Encoding with Deterministic Rotation Order -----
        # For each qubit, determine its rotation order based on q mod 3 and apply 8 rotations
        for q in range(self.n_qubits):
            start_idx = q * 8
            block = x[start_idx:start_idx + 8]

            # Determine previous and next block indices using cyclic boundaries (0-indexed)
            prev_q = (q - 1) % self.n_qubits
            next_q = (q + 1) % self.n_qubits
            mix_term = self.lambda_prev * x[prev_q * 8] + self.lambda_next * x[next_q * 8]

            # Select rotation order based on qubit index mod 3
            rem = q % 3
            if rem == 0:
                # Order: RX, RY, RZ repeated
                rotation_order = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']
            elif rem == 1:
                # Order: RY, RZ, RX repeated
                rotation_order = ['y', 'z', 'x', 'y', 'z', 'x', 'y', 'z']
            else:
                # rem == 2: Order: RZ, RX, RY repeated
                rotation_order = ['z', 'x', 'y', 'z', 'x', 'y', 'z', 'x']

            # Apply 8 rotations for the current qubit
            for i in range(8):
                # Compute rotation angle with mixing
                angle = self.beta_list[q] * 2 * np.pi * (block[i] + mix_term)
                # Apply rotation based on the chosen axis
                if rotation_order[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif rotation_order[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif rotation_order[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- Layer 2: U_E - Ladder Entanglement -----
        # Sequential CNOTs from qubit 0 to qubit n_qubits-1, then a cyclic CNOT from last to first qubit
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # ----- Layer 3: U_R2 - Common Reuploading Layer -----
        # For each qubit, apply 8 rotations using the fixed order [R_z, R_y, R_x, R_z, R_y, R_x, R_z, R_y]
        for q in range(self.n_qubits):
            start_idx = q * 8
            block = x[start_idx:start_idx + 8]
            for i in range(8):
                angle = self.gamma * 2 * np.pi * block[i]
                if self.rotation_order_R2[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif self.rotation_order_R2[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif self.rotation_order_R2[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- Layer 4: U_all - All-to-All Entanglement -----
        # Apply CNOT gates between every distinct pair of qubits (q < p)
        for q in range(self.n_qubits):
            for p in range(q + 1, self.n_qubits):
                qml.CNOT(wires=[q, p])
