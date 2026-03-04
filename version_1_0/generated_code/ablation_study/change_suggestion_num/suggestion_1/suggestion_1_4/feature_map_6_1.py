import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Terminal R_z Feature Map.

    This feature map encodes an 80-dimensional normalized input (obtained via PCA) into a quantum state for a 10-qubit system in two stages.
    In the first stage (layers 1 through 7), each block of 10 features is used to apply R_y rotations with a scaling factor π on each qubit,
    followed by a chain of CNOT gates to enforce entanglement and coherent phase buildup. In the final stage (layer 8), the last block
    of 10 features is encoded using R_z rotations with a scaling factor π/3, and a similar chain of CNOT gates is applied to maintain entanglement.

    The overall unitary encoding is given by:
      |Φ(x)⟩ = [∏_{j=1}^{7} (∏_{i=1}^{10} R_y(π · x_{10(j-1)+i})  ∏_{i=1}^{9} CNOT(i,i+1))]
               [∏_{i=1}^{10} R_z((π/3) · x_{70+i})  ∏_{i=1}^{9} CNOT(i,i+1)] |0⟩^⊗10

    Note:
      - This approach uses fixed, linear rotations and pre-determined scaling factors, ensuring a consistent quantum feature encoding
        ideal for quantum kernel methods. The circuit has a clear two-stage structure, where the first stage repeatedly reuploads data
        through R_y rotations and the second stage applies a terminal R_z transformation.
    """
    def __init__(self, n_qubits: int, num_layers: int = 8,
                 rotation_scale_Ry: float = np.pi,
                 rotation_scale_Rz: float = np.pi/3) -> None:
        """Initialize the Uniform R_y Reuploading with Terminal R_z Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input and 8 layers, n_qubits should be 10.
            num_layers (int, optional): Total number of layers. Default is 8 (7 layers with R_y and 1 layer with R_z).
            rotation_scale_Ry (float, optional): Scaling factor for R_y rotations (default: π).
            rotation_scale_Rz (float, optional): Scaling factor for R_z rotations (default: π/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.rotation_scale_Ry: float = rotation_scale_Ry
        self.rotation_scale_Rz: float = rotation_scale_Rz
        # Total features = n_qubits * num_layers; expected to be 80 for 10 qubits and 8 layers
        self.total_features: int = self.n_qubits * self.num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform R_y Reuploading with Terminal R_z Feature Map.

        The circuit is constructed in two stages:
          - Stage 1 (Layers 1 through 7):
              For each layer j = 1,...,7, the corresponding block of 10 features is used to apply an R_y rotation on each qubit with
              an angle = π * feature_value, followed by a chain of CNOT gates (from qubit 0 to 1, 1 to 2, ..., 8 to 9).
          - Stage 2 (Layer 8):
              The final block of 10 features is used to apply an R_z rotation on each qubit with an angle = (π/3) * feature_value,
              followed by a chain of CNOT gates.

        Args:
            x (np.ndarray): Input feature vector with shape (total_features,), where total_features = num_layers * n_qubits.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # Stage 1: Layers 1 through 7 with uniform R_y rotations
        for layer in range(self.num_layers - 1):  # layers 0 to 6 (1-indexed: 1-7)
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply R_y rotation on each qubit with scaling factor π
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Stage 2: Final layer (Layer 8) with terminal R_z rotation
        start_idx = (self.num_layers - 1) * self.n_qubits
        end_idx = start_idx + self.n_qubits
        feature_block = x[start_idx:end_idx]

        # Apply R_z rotation on each qubit with scaling factor π/3
        for qubit in range(self.n_qubits):
            angle = self.rotation_scale_Rz * feature_block[qubit]
            qml.RZ(phi=angle, wires=qubit)

        # Apply a chain of CNOT gates for entanglement in the final layer
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
