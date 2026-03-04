import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Single-Layer Disjoint Block Encoding with Fully-Connected Entanglement Feature Map.

    This feature map partitions an 80-dimensional input vector into 10 disjoint blocks, one for each qubit.
    For a 10-qubit simulator, each qubit receives 8 features. For each feature in its block, the qubit applies
    an RY rotation followed by an RZ rotation with rotation angles scaled by pre-calibrated factors (alpha and beta).
    After the local encoding, a fully-connected entanglement layer is implemented using controlled-Z (CZ) gates between
    every pair of qubits. This approach integrates the local encodings into a global feature representation and
    enhances quantum kernel expressivity in applications such as QSVM.
    
    The circuit implements the following operation:
        |Φ(x)⟩ = U_FC (⊗_{i=1}^{10} ∏_{j=1}^{8} RZ(β_i * x_{8(i-1)+j}) RY(α_i * x_{8(i-1)+j})) |0⟩^{⊗10}
    where U_FC = ∏_{i<j} CZ_{ij} represents the fully-connected entanglement operator.
    """

    def __init__(self, n_qubits: int, alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Single-Layer Disjoint Block Encoding with Fully-Connected Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for an 80-dimensional input vector).
            alpha_vals (list, optional): Pre-calibrated scaling factors for RY rotations per qubit. Defaults to [1.0] * n_qubits.
            beta_vals (list, optional): Pre-calibrated scaling factors for RZ rotations per qubit. Defaults to [1.0] * n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        if alpha_vals is None:
            self.alpha_vals = [1.0] * n_qubits
        else:
            if len(alpha_vals) != n_qubits:
                raise ValueError(f"alpha_vals must be of length {n_qubits}")
            self.alpha_vals = alpha_vals

        if beta_vals is None:
            self.beta_vals = [1.0] * n_qubits
        else:
            if len(beta_vals) != n_qubits:
                raise ValueError(f"beta_vals must be of length {n_qubits}")
            self.beta_vals = beta_vals

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Single-Layer Disjoint Block Encoding with Fully-Connected Entanglement feature map.

        The circuit performs the following steps:
          1. Partition the input x (80-dimensional) into n_qubits disjoint blocks. For a 10-qubit simulator, each block
             contains 8 features.
          2. For each qubit i, for each feature in its block, apply an RY rotation (with angle = alpha_vals[i]*feature)
             followed by an RZ rotation (with angle = beta_vals[i]*feature).
          3. Apply a fully-connected entanglement layer by executing controlled-Z (CZ) gates between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).

        Raises:
            ValueError: If the input dimension is not divisible by the number of qubits.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits

        # Local disjoint block encoding: each qubit processes its dedicated block of features
        for qubit in range(self.n_qubits):
            block_start = qubit * block_size
            for j in range(block_size):
                feature_index = block_start + j
                # Apply RY rotation first with angle scaled by the pre-calibrated alpha for this qubit
                angle_ry = self.alpha_vals[qubit] * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])
                
                # Follow with RZ rotation with angle scaled by the pre-calibrated beta for this qubit
                angle_rz = self.beta_vals[qubit] * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[qubit])

        # Fully-connected entanglement: apply CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
