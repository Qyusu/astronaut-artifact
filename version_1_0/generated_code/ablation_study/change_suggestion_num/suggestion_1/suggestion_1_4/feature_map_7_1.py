import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Reversal Permutation Feature Map.

    This feature map encodes an 80-dimensional normalized input (obtained via PCA) using a 10-qubit system.
    The input vector is split into 8 blocks of 10 features each. In layers 1 through 4, the data is encoded directly
    using R_y rotations with angles equal to π times the feature value on each qubit followed by a fixed chain of
    CNOT gates to entangle qubits. After the fourth layer, a fixed reversal permutation (which maps qubit i to qubit
    (11 - i)) is applied. Then, layers 5 through 8 are applied on the permuted qubit ordering to capture richer
    inter-qubit correlations.

    The circuit follows the formula:
       |Φ(x)⟩ = [∏_(j=5)^(8) { ∏_(i=1)^(10) R_y(π⋅x_(10(j-1)+i)) ⋅ ∏_(i=1)^(9) CNOT(i,i+1) }]
               ⋅ P_rev ⋅
               [∏_(j=1)^(4) { ∏_(i=1)^(10) R_y(π⋅x_(10(j-1)+i)) ⋅ ∏_(i=1)^(9) CNOT(i,i+1) }]
               |0⟩^(⊗10),
    where P_rev reorders the qubits such that qubit i is mapped to qubit (11 - i).
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, reversal_index: int = 4, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the Uniform R_y Reuploading with Reversal Permutation Feature Map.

        Args:
            n_qubits (int): Number of qubits. (For an 80-dimensional input with 8 layers, n_qubits should be 10.)
            num_layers (int, optional): Total number of layers in the circuit. Default is 8.
            reversal_index (int, optional): Layer index after which the reversal permutation is applied. Default is 4.
            rotation_scale_Ry (float, optional): Scaling factor for R_y rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.reversal_index: int = reversal_index
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total features must equal num_layers * n_qubits (should be 80 for this design)
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform R_y Reuploading with Reversal Permutation Feature Map.

        The circuit is implemented as follows:
          1. For layers 1 to reversal_index (layers 1-4):
             - Use a block of n_qubits features to apply R_y rotations on each qubit with angles = rotation_scale_Ry * feature_value.
             - Apply a chain of CNOT gates sequentially from qubit 0 to qubit 1, 1 to 2, etc., to introduce entanglement.
          2. Apply a reversal permutation (P_rev) which swaps qubits pairwise (e.g., swap qubit 0 with 9, 1 with 8, etc.).
          3. For layers reversal_index+1 to num_layers (layers 5-8):
             - Use the next blocks of n_qubits features to similarly apply R_y rotations and a chain of CNOT gates on the permuted qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). Features should be normalized to [0, 1].
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # --- Encode layers 1 to reversal_index (e.g., layers 1-4) ---
        for layer in range(self.reversal_index):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotation on each qubit using the corresponding feature value scaled by π
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # --- Apply the reversal permutation operator ---
        # This operator reverses the qubits order, mapping qubit i to qubit (n_qubits - 1 - i)
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

        # --- Encode layers (reversal_index+1) to num_layers (e.g., layers 5-8) ---
        for layer in range(self.reversal_index, self.num_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotation on each qubit using the corresponding feature value scaled by π
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
