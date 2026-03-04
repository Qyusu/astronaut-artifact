import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Terminal R_z Enhanced Uniform Reuploading Feature Map.

    This feature map encodes an 80-dimensional normalized input (obtained via PCA) into a quantum state.
    The encoding scheme is as follows:
      - The input is divided into 8 consecutive blocks of 10 features each (assuming 10 qubits).
      - The first 7 blocks (features 0 to 69) are processed in 7 successive layers. In each layer, every qubit
        undergoes an R_y rotation with angle (π * x) (where x is the corresponding feature) followed by a 
        chain of CNOT gates connecting qubits 0→1, 1→2, …, 8→9, which ensures uniform entanglement.
      - The final block (features 70 to 79) is embedded using a terminal layer of R_z rotations with angle ((π/3) * x)
        on each qubit, again followed by the same chain of CNOT gates.

    The overall circuit is thus given by:
        |Φ(x)⟩ = [∏_{j=1}^{7} (∏_{i=1}^{10} R_y(π·x_{10(j-1)+i}) · ∏_{i=1}^{9} CNOT(i, i+1))]
                  · (∏_{i=1}^{10} R_z((π/3)·x_{70+i}) · ∏_{i=1}^{9} CNOT(i, i+1)) |0⟩^(⊗10)
    
    Note:
      - Although the design is formulated for a 10-qubit system (to accommodate 80 features), the structure does not
        fundamentally depend on the number of qubits.
      - All rotations use fixed, non-trainable parameters proportional to the input features.
    """

    def __init__(self, n_qubits: int, num_ry_layers: int = 7, rotation_scale_Ry: float = np.pi, 
                 rotation_scale_Rz: float = np.pi/3) -> None:
        """Initialize the Terminal R_z Enhanced Uniform Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            num_ry_layers (int, optional): Number of R_y layers for uniform reuploading. Default is 7.
            rotation_scale_Ry (float, optional): Scaling factor for R_y rotations (default: π).
            rotation_scale_Rz (float, optional): Scaling factor for the terminal R_z rotations (default: π/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_ry_layers: int = num_ry_layers
        self.rotation_scale_Ry: float = rotation_scale_Ry
        self.rotation_scale_Rz: float = rotation_scale_Rz
        # The total number of features required = (num_ry_layers + 1) * n_qubits
        self.total_features: int = self.n_qubits * (self.num_ry_layers + 1)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Terminal R_z Enhanced Uniform Reuploading Feature Map.
        
        The circuit is constructed in two stages:
          1. Uniform Reuploading Stage (Layers 1–7):
             For each of the first num_ry_layers blocks, apply an R_y rotation on each qubit with angle = π * x
             followed by a chain of CNOT gates to create entanglement.
          2. Terminal R_z Stage (Layer 8):
             The final block is processed with R_z rotations on each qubit with angle = (π/3) * x, 
             followed by the same CNOT chain.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,), where total_features = (num_ry_layers + 1) * n_qubits.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # Stage 1: Uniform Reuploading with R_y rotations (first num_ry_layers blocks)
        for layer in range(self.num_ry_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block = x[start_idx:end_idx]

            # Apply R_y rotation for each qubit with angle = π * feature value
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a chain of CNOT gates: qubit 0->1, 1->2, ..., (n_qubits-2)->(n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Stage 2: Terminal R_z layer (final block)
        start_idx = self.num_ry_layers * self.n_qubits
        end_idx = start_idx + self.n_qubits
        block = x[start_idx:end_idx]

        # Apply R_z rotation for each qubit with angle = (π/3) * feature value
        for qubit in range(self.n_qubits):
            angle = self.rotation_scale_Rz * block[qubit]
            qml.RZ(phi=angle, wires=qubit)

        # Apply the same chain of CNOT gates for entanglement
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
