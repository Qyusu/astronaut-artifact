import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Reversal Permutation and Hadamard Layer Feature Map.

    This feature map encodes an 80-dimensional, PCA-reduced input using a 10-qubit system. The input is divided into 8
    sequential blocks of 10 features. In the first 4 layers, the circuit applies R_y rotations (with angles given by π * feature)
    on each qubit followed by a chain of CNOT gates to entangle neighboring qubits. After these 4 layers, a fixed reversal
    permutation operator is applied, which reorders the qubits by mapping qubit i to qubit (9 - i) (i.e., reversing the order
    of qubits). Immediately following the reversal, a Hadamard gate is applied to each qubit, creating a uniform superposition
    that enhances interference. Finally, the circuit reuploads the remaining 4 blocks (layers 5 through 8) using the same
    R_y rotations and chain CNOT entanglement.

    The overall circuit is given by:
      |Φ(x)⟩ = [∏_{j=5}^{8} (∏_{i=1}^{10} R_y(π x_{10(j-1)+i}) · ∏_{i=1}^{9} CNOT(i, i+1))] ·
                (H^{⊗10}) · P_rev ·
                [∏_{j=1}^{4} (∏_{i=1}^{10} R_y(π x_{10(j-1)+i}) · ∏_{i=1}^{9} CNOT(i, i+1))]
                |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, reversal_index: int = 4, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the Uniform R_y Reuploading with Reversal Permutation and Hadamard Layer Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this should be 10.
            num_layers (int, optional): Total number of layers in the circuit. Default is 8.
            reversal_index (int, optional): The layer index after which the reversal permutation (and Hadamard layer) is applied.
                                            Default is 4.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.reversal_index: int = reversal_index
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total number of features must equal num_layers * n_qubits (80 features for 10 qubits and 8 layers)
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using R_y rotations, chain CNOT entanglement,
        a reversal permutation followed by a Hadamard layer, and further data reuploading.

        The circuit applies:
          1. Layers 1 to reversal_index (layers 1-4):
             - For each layer, apply R_y(π * x) on each qubit based on the corresponding block of 10 features.
             - Follow with a sequential chain of CNOT gates between adjacent qubits.
          2. Apply a reversal permutation that reverses the qubit order (i.e., swaps qubit 0 with 9, 1 with 8, etc.).
          3. Apply a Hadamard gate on every qubit (H^{⊗10}).
          4. Layers (reversal_index+1) to num_layers (layers 5-8) are implemented in the same way as layers 1-4.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). Each feature should be normalized to [0, 1].
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # --- Encode layers 1 to reversal_index (layers 1-4) ---
        for layer in range(self.reversal_index):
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

        # --- Apply the reversal permutation operator (P_rev) ---
        # This operator reverses the order of the qubits: mapping qubit i to qubit (n_qubits-1-i)
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

        # --- Apply the Hadamard layer (H^(⊗n_qubits)) ---
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=qubit)

        # --- Encode layers (reversal_index+1) to num_layers (layers 5-8) ---
        for layer in range(self.reversal_index, self.num_layers):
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
