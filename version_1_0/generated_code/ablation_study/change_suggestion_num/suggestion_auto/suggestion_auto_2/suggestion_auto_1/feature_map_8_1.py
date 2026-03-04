import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Simplified Single-Reuploading Ring Feature Map (Trial 8)

    In this design, the 80-dimensional input vector is divided into 10 distinct blocks of 8 features,
    with each block mapped to a different qubit. In the first encoding layer U_R1, each qubit performs
    eight rotations following a fixed non-commuting sequence: [RX, RY, RZ, RX, RY, RZ, RX, RY].
    The rotation angles are computed as:
            beta_q * 2π * x_{8(q-1)+i}
    After a pre-processing normalization (performed on each block to stabilize the rotation angles),
    a ring entanglement layer U_E is applied via a cyclic series of CNOT gates (connecting qubit 1 to 2, 2 to 3, …,
    and finally qubit 10 back to qubit 1). 
    Following entanglement, a single reuploading layer U_R2 is applied using an alternate rotation ordering
    [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]. Each rotation angle in U_R2 is computed as:
            beta'_q * 2π * ( x_{8(q-1)+i} + λ * x_{8((q-2) mod n_qubits)+1} )
    where the mixing term is the first feature of the preceding block (using cyclic indexing).

    All parameters (beta, beta', and λ) are fixed and calibrated offline.
    """

    def __init__(self,
                 n_qubits: int,
                 beta_list: list = None,
                 beta_prime_list: list = None,
                 lambda_val: float = 0.1) -> None:
        """
        Initialize the Simplified Single-Reuploading Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): Scaling factors for the initial encoding layer U_R1 for each qubit.
                                         If None, defaults to 1.0 for every qubit.
            beta_prime_list (list, optional): Scaling factors for the reuploading layer U_R2 for each qubit.
                                               If None, defaults to 1.0 for every qubit.
            lambda_val (float, optional): Fixed small mixing weight contributed from the preceding block's first feature. 
                                          Defaults to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set scaling factors for the initial encoding U_R1
        if beta_list is None:
            self.beta_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have length equal to n_qubits")
            self.beta_list = beta_list

        # Set scaling factors for the reuploading layer U_R2
        if beta_prime_list is None:
            self.beta_prime_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_prime_list) != n_qubits:
                raise ValueError("beta_prime_list must have length equal to n_qubits")
            self.beta_prime_list = beta_prime_list

        self.lambda_val: float = lambda_val

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Simplified Single-Reuploading Ring Feature Map (Trial 8).

        The circuit is constructed as follows:
          1. Pre-processing: Block-wise L2 normalization is performed on the input to stabilize rotation angles.
          2. U_R1(x): Each qubit q applies 8 rotations using the fixed order [RX, RY, RZ, RX, RY, RZ, RX, RY]
             with rotation angles computed as beta_list[q] * 2π * x_block, where x_block corresponds to the
             features in block q.
          3. U_E(x): A ring entanglement layer is applied by sequentially entangling qubits with CNOT gates in a
             cyclic manner (from qubit 0 to 1, 1 to 2, ..., and finally qubit n_qubits-1 to 0).
          4. U_R2(x): A single reuploading layer is applied with an alternate rotation order [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
             For each qubit, the rotation angles are computed as beta_prime_list[q] * 2π * (x_block + lambda_val * mix),
             where mix is the first feature of the preceding block determined via cyclic indexing.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For a 10-qubit implementation, shape is (80,).
        """
        expected_features = self.n_qubits * 8

        # Adjust input vector length: pad with zeros or truncate to the expected number of features
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]

        # ----- Pre-processing: Block-wise L2 Normalization -----
        # Normalize each block of 8 features to ensure consistent scaling
        x_norm = np.copy(x)
        for q in range(self.n_qubits):
            start_idx = q * 8
            block = x_norm[start_idx:start_idx + 8]
            norm_val = np.linalg.norm(block)
            if norm_val > 0:
                x_norm[start_idx:start_idx + 8] = block / norm_val
            # If norm is zero, leave the block unchanged

        # ----- Layer 1: U_R1 - Initial Encoding -----
        # Fixed rotation order for U_R1: [RX, RY, RZ, RX, RY, RZ, RX, RY]
        rotation_order_R1 = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']
        for q in range(self.n_qubits):
            start_idx = q * 8
            for i in range(8):
                angle = self.beta_list[q] * 2 * np.pi * x_norm[start_idx + i]
                if rotation_order_R1[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif rotation_order_R1[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif rotation_order_R1[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])

        # ----- Layer 2: U_E - Ring Entanglement -----
        # Apply CNOT gates in a ring: qubit 0->1, 1->2, ..., n_qubits-2 -> n_qubits-1, and n_qubits-1 -> 0
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # ----- Layer 3: U_R2 - Reuploading Layer -----
        # Alternate rotation order for U_R2: [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
        rotation_order_R2 = ['z', 'x', 'y', 'z', 'x', 'y', 'z', 'x']
        for q in range(self.n_qubits):
            start_idx = q * 8
            # Determine the preceding block (using cyclic boundaries) for the mixing term
            prev_q = (q - 1) % self.n_qubits
            mix_value = x_norm[prev_q * 8]  # first feature of the preceding block
            for i in range(8):
                angle = self.beta_prime_list[q] * 2 * np.pi * (x_norm[start_idx + i] + self.lambda_val * mix_value)
                if rotation_order_R2[i] == 'x':
                    qml.RX(phi=angle, wires=[q])
                elif rotation_order_R2[i] == 'y':
                    qml.RY(phi=angle, wires=[q])
                elif rotation_order_R2[i] == 'z':
                    qml.RZ(phi=angle, wires=[q])
