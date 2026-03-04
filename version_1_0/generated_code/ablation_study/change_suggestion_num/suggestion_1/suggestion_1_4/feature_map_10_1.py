import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Mid-Circuit Permutation Feature Map.

    This feature map encodes an 80-dimensional (PCA-reduced) input into a 10-qubit quantum circuit.
    The circuit is structured as follows:
      1. Layers 1 through 4: For each layer, apply an R_y rotation on every qubit with an angle = π * feature_value,
         where the features are taken sequentially in blocks of 10. A fixed chain of CNOT gates (connecting qubit i to i+1)
         is applied right after the rotations to create entanglement and facilitate coherent phase buildup.
      2. Mid-Circuit Permutation: A fixed permutation operator is applied (here implemented as a reversal permutation
         that swaps qubit 0 with qubit 9, qubit 1 with qubit 8, etc.) to redistribute the encoded information across
         the quantum register.
      3. Layers 5 through 8: The procedure of applying uniform R_y rotations and a sequential chain of CNOT gates is
         repeated with the remaining 4 blocks of features, further reinforcing the quantum data encoding.

    The overall circuit is given by:
        |Φ(x)⟩ = (∏_{j=5}^{8}[∏_{i=1}^{10} R_y(π * x_{10(j-1)+i}) followed by CNOT chain])
                 · P · (∏_{j=1}^{4}[∏_{i=1}^{10} R_y(π * x_{10(j-1)+i}) followed by CNOT chain])
                 |0⟩^(⊗10),
    where P is the mid-circuit permutation operator.
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, permutation_layer: int = 4, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input with 8 layers).
            num_layers (int, optional): Total number of layers in the feature map. Defaults to 8.
            permutation_layer (int, optional): The layer after which the mid-circuit permutation is applied. Defaults to 4.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotations (typically π). Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.permutation_layer: int = permutation_layer
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total features count should equal num_layers * n_qubits. For 8 layers and 10 qubits, it is 80.
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Uniform R_y Reuploading with Mid-Circuit Permutation feature map.

        The circuit is divided into three sections:
          1. Layers 1 to permutation_layer (layers 1-4):
             - For each layer, the circuit applies R_y rotations on every qubit using angles computed as
               π multiplied by the corresponding feature (features are grouped into blocks of 10).
             - A chain of CNOT gates is applied after the rotations to couple neighboring qubits.
          2. A fixed mid-circuit permutation (a reversal permutation) is applied to reassign qubit indices,
             effectively swapping qubit 0 with qubit 9, qubit 1 with qubit 8, etc.
          3. Layers permutation_layer+1 to num_layers (layers 5-8):
             - The same pattern of R_y rotations and CNOT chains is applied with the remaining blocks of features.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). Each value should be normalized to the range [0, 1].
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # --- Encode layers 1 to permutation_layer (Layers 1-4) ---
        for layer in range(self.permutation_layer):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotations on each qubit with angle = π * feature_value
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a sequential chain of CNOT gates (from qubit i to i+1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # --- Mid-Circuit Permutation Operator ---
        # Implement a reversal permutation: swap qubit 0 with 9, 1 with 8, etc.
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

        # --- Encode layers permutation_layer+1 to num_layers (Layers 5-8) ---
        for layer in range(self.permutation_layer, self.num_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotations on each qubit using the corresponding feature value
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a sequential chain of CNOT gates to entangle adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # End of feature map circuit. No measurements or state readouts are performed in this function.
