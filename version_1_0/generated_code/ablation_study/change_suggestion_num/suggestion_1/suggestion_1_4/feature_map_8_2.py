import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Cyclic Permutation and Hadamard Layer Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input using a quantum circuit on n_qubits (typically 10).
    The input is divided into 8 equal blocks. In layers 1 to 4, the circuit applies R_y rotations (with angles given by π * x)
    on each qubit followed by a sequential chain of CNOT gates to entangle adjacent qubits. Then, a cyclic permutation operator
    is applied, which cyclically shifts the qubit states (i.e., the state from qubit n_qubits-1 moves to qubit 0, and each other
    qubit’s state shifts to the next higher index). Immediately after, a Hadamard gate is applied on every qubit to enhance
    mixing. Finally, layers 5 to 8 reupload the remaining data using the same R_y rotations and CNOT entanglement.

    The overall circuit is described by:
      |Φ(x)⟩ = [∏_{j=5}^{8} (∏_{i=1}^{n_qubits} R_y(π * x_{n_qubits*(j-1)+i}) · ∏_{i=1}^{n_qubits-1} CNOT(i, i+1))] ·
                (H^(⊗ n_qubits)) · P_cyc ·
                [∏_{j=1}^{4} (∏_{i=1}^{n_qubits} R_y(π * x_{n_qubits*(j-1)+i}) · ∏_{i=1}^{n_qubits-1} CNOT(i, i+1))] |0⟩^(⊗ n_qubits).
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, permutation_layer: int = 4, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the Uniform R_y Reuploading with Cyclic Permutation and Hadamard Layer Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this should be 10.
            num_layers (int, optional): Total number of layers in the circuit. Defaults to 8.
            permutation_layer (int, optional): Number of layers before applying cyclic permutation and Hadamard layer. Defaults to 4.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.permutation_layer: int = permutation_layer
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total number of features should equal num_layers * n_qubits (80 for 10 qubits and 8 layers)
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit performs the following steps:
          1. Layers 1 to permutation_layer (layers 1-4):
             - For each layer, apply R_y(π * x) on each qubit using a block of features.
             - Follow with a sequential chain of CNOT gates for entanglement.
          2. Apply a cyclic permutation operator (P_cyc) that cyclically shifts the qubits using SWAP gates.
          3. Apply a Hadamard layer (H^(⊗ n_qubits)) to all qubits.
          4. Layers (permutation_layer+1) to num_layers (layers 5-8):
             - Reupload the remaining data using the same R_y rotations and chain CNOT entanglement.

        Args:
            x (np.ndarray): Input data vector with shape (80,). Each feature should be normalized to [0.0, 1.0].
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
            
            # Apply a chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # --- Apply the cyclic permutation operator (P_cyc) ---
        # This cyclically shifts qubit states: the state from the last qubit moves to the first qubit,
        # and each other qubit's state shifts to the next higher index.
        for i in reversed(range(self.n_qubits - 1)):
            qml.SWAP(wires=[i, i + 1])
        
        # --- Apply the Hadamard layer (H^(⊗ n_qubits)) ---
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=qubit)
        
        # --- Encode layers permutation_layer+1 to num_layers (layers 5-8) ---
        for layer in range(self.permutation_layer, self.num_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]
            
            # Apply R_y rotations on each qubit with angle = π * feature value
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
