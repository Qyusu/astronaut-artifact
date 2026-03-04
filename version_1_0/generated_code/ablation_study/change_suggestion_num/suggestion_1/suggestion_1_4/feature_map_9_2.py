import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Pure Uniform R_y Reuploading with Permutation Feature Map.

    This feature map encodes an 80-dimensional input (obtained e.g. by PCA) into a 10-qubit quantum circuit.
    The encoding is performed in two blocks separated by a fixed permutation operator. Specifically:
      1. Layers 1 to 4: For each layer, the circuit applies R_y rotations on each qubit with an angle = π * x, 
         where x is the assigned feature from one of the 4 blocks (each block of 10 features), and then a chain 
         of CNOT gates (between adjacent qubits) is applied to provide entanglement.
      2. A fixed permutation operator (here implemented as a reversal using SWAP gates) is applied to remap the qubits.
      3. Layers 5 to 8: The remaining 4 blocks (each of 10 features) are then encoded using the same R_y rotations 
         and sequential CNOT chain.

    The overall circuit is given by:
      |Φ(x)⟩ = (∏_{j=5}^{8}[∏_{i=1}^{10} R_y(π · x_{10(j-1)+i})  followed by CNOT chain])
                · P · (∏_{j=1}^{4}[∏_{i=1}^{10} R_y(π · x_{10(j-1)+i}) followed by CNOT chain]) |0⟩^(⊗10),
    where P is the fixed qubit permutation operator.
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, permutation_layer: int = 4, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the Pure Uniform R_y Reuploading with Permutation feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input with 8 layers).
            num_layers (int, optional): Total number of layers. Defaults to 8.
            permutation_layer (int, optional): Number of layers before applying the permutation operator. Defaults to 4.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.permutation_layer: int = permutation_layer
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total features is num_layers * n_qubits (e.g., 8*10 = 80 features expected)
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Pure Uniform R_y Reuploading with Permutation feature map.

        The procedure is divided into three sections:
          1. Encode the first block of layers (layers 1 through permutation_layer) by applying:
             - R_y rotations with angle = π * x for each qubit (using each block of 10 features).
             - A sequential chain of CNOT gates to entangle adjacent qubits.
          2. Apply a fixed permutation operator that remaps the qubits (here, a reversal permutation is used).
          3. Encode the second block of layers (layers permutation_layer+1 through num_layers) using
             the same pattern of R_y rotations followed by a CNOT chain.

        Args:
            x (np.ndarray): Input vector of features with shape (80,). Each feature should be in the range [0, 1].
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # --- Encode layers 1 to permutation_layer (layers 1-4) ---
        for layer in range(self.permutation_layer):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]
            
            # Apply R_y rotations on each qubit with angle = π * feature value
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # --- Apply the fixed permutation operator ---
        # Here a reversal permutation is implemented: qubit 0 <-> qubit (n_qubits-1), 1 <-> (n_qubits-2), etc.
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])
        
        # --- Encode layers permutation_layer+1 to num_layers (layers 5-8) ---
        for layer in range(self.permutation_layer, self.num_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]
            
            # Apply R_y rotations on each qubit with angle = π * feature value
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
