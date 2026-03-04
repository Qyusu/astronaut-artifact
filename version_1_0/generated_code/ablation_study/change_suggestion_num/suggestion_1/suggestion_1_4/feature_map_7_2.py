import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Cyclic Permutation Feature Map.

    This feature map encodes an 80-dimensional, PCA-reduced input using a 10-qubit system. The 80-dimensional
    input is split into 8 blocks (one block per layer). Layers 1 to 4 encode data via R_y rotations (with angles
    given by π multiplied by the corresponding feature value) on each qubit and then entangle the qubits using a
    sequential chain of CNOT gates. After the fourth layer, a fixed cyclic permutation operator is applied that
    cyclically shifts the qubit indices by one (i.e., mapping qubit 0→1, 1→2, …, 8→9, 9→0). This permutation
    redistributes the encoded information, so that in layers 5 to 8 the features are reuploaded in a new qubit order,
    thereby enriching global correlations.

    The circuit follows the formula:

       |Φ(x)⟩ = [∏_(j=5)^(8) { ∏_(i=1)^(10) R_y(π⋅x_(10(j-1)+i)) ⋅ ∏_(i=1)^(9) CNOT(i,i+1) }]
                ⋅ P_cyc ⋅
                [∏_(j=1)^(4) { ∏_(i=1)^(10) R_y(π⋅x_(10(j-1)+i)) ⋅ ∏_(i=1)^(9) CNOT(i,i+1) }]
                |0⟩^(⊗10),

    where P_cyc implements the cyclic permutation by mapping qubit i to qubit ((i mod 10) + 1).
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, cyclic_index: int = 4, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the Uniform R_y Reuploading with Cyclic Permutation Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this should be 10.
            num_layers (int, optional): Total number of layers in the circuit. Default is 8.
            cyclic_index (int, optional): Layer index after which the cyclic permutation is applied. Default is 4.
            rotation_scale_Ry (float, optional): Scaling factor for R_y rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.cyclic_index: int = cyclic_index
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total number of features should equal num_layers * n_qubits (80 in this design)
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform R_y Reuploading with Cyclic Permutation Feature Map.

        The circuit construction is divided into three parts:
          1. Layers 1 to cyclic_index (layers 1-4):
             - For each layer, a block of n_qubits features is used to apply R_y rotations on each qubit with
               angles = rotation_scale_Ry * feature_value.
             - A chain of CNOT gates (from qubit 0 to qubit 1, 1 to 2, etc.) is applied for entanglement.
          2. A fixed cyclic permutation operator P_cyc is applied, which cyclically shifts the qubit ordering by one.
             This is implemented by a sequence of SWAP gates arranged in reverse order:
                 for i in range(n_qubits-1, 0, -1):
                     SWAP between qubit (i-1) and qubit i
          3. Layers (cyclic_index+1) to num_layers (layers 5-8) are applied with the same data encoding strategy
             on the permuted qubit ordering.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). Features should be normalized to [0, 1].
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # --- Encode layers 1 to cyclic_index (e.g., layers 1-4) ---
        for layer in range(self.cyclic_index):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotations on each qubit using the corresponding feature value scaled by π
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # --- Apply the cyclic permutation operator P_cyc ---
        # This operator cyclically shifts the qubits: mapping qubit 0→1, 1→2, ..., (n_qubits-1)→0
        # It is implemented by a series of SWAP gates in reverse order.
        for i in range(self.n_qubits - 1, 0, -1):
            qml.SWAP(wires=[i - 1, i])

        # --- Encode layers (cyclic_index+1) to num_layers (e.g., layers 5-8) ---
        for layer in range(self.cyclic_index, self.num_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotations on each qubit using the corresponding feature value scaled by π
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
