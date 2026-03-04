import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Permutation and Terminal Hadamard Block Feature Map.

    This feature map encodes an 80-dimensional (8 blocks × 10 features) input vector into a quantum circuit.
    It performs the following steps:
      1. Layers 1-4: For each layer, apply R_y rotations on each qubit with an angle = π * x and then apply a chain of CNOT gates.
      2. Apply a predetermined reversal permutation operator (P_rev) that remaps the qubits in reverse order.
      3. Layers 5-8: Continue encoding with additional R_y rotations and CNOT chains using the next feature blocks.
      4. Apply a terminal Hadamard layer (H^(⊗10)) across all qubits for global state mixing.

    The overall circuit is given by:
      |Φ(x)⟩ = H^(⊗10) · [∏_{j=5}^{8} ( ∏_{i=1}^{10} R_y(π · x_{10(j-1)+i}) · ∏_{i=1}^{9} CNOT(i, i+1) )] ·
                P_rev · [∏_{j=1}^{4} ( ∏_{i=1}^{10} R_y(π · x_{10(j-1)+i}) · ∏_{i=1}^{9} CNOT(i, i+1) )] |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, permutation_layer: int = 4, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits (for 80-dimensional input and 8 layers, n_qubits should be 10).
            num_layers (int, optional): Total number of layers. Defaults to 8.
            permutation_layer (int, optional): Number of layers before applying the reversal permutation operator. Defaults to 4.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.permutation_layer: int = permutation_layer
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total features must be equal to num_layers * n_qubits (e.g., 8*10 = 80)
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        The procedure is as follows:
          1. For layers 1 to permutation_layer (layers 1-4):
             - Apply R_y rotations on each qubit using angles π * feature_value from the block.
             - Apply a sequential chain of CNOT gates over adjacent qubits.
          2. Apply a reversal permutation operator (P_rev) which swaps qubits to reverse their order.
          3. For layers permutation_layer+1 to num_layers (layers 5-8):
             - Reupload the remaining features using the same R_y rotations and CNOT chain.
          4. Apply a terminal Hadamard layer (H^(⊗ n_qubits)) to all qubits.

        Args:
            x (np.ndarray): Input vector of features with shape (80,). Each feature should be in the range [0.0, 1.0].
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # --- Encode layers 1 to permutation_layer (layers 1-4) ---
        for layer in range(self.permutation_layer):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotations with angle = π * feature value on each qubit
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # --- Apply the reversal permutation operator (P_rev) ---
        # This operator maps qubit 0 <-> qubit (n_qubits-1), qubit 1 <-> qubit (n_qubits-2), etc.
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

        # --- Encode layers permutation_layer+1 to num_layers (layers 5-8) ---
        for layer in range(self.permutation_layer, self.num_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]
            
            # Apply R_y rotations with angle = π * feature value on each qubit
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # --- Apply the terminal Hadamard layer (H^(⊗ n_qubits)) ---
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=qubit)
