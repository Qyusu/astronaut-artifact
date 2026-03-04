import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Interleaved R_y-R_x Reuploading Chain Feature Map.

    This feature map encodes an 80-dimensional normalized input (obtained via PCA) into a quantum state.
    The encoding scheme is as follows:
      - The 80-dimensional input is divided into 8 blocks of 10 features each (assuming n_qubits = 10).
      - For layers 1, 2, 3, 5, 6, and 7, each qubit undergoes an R_y rotation with an angle computed as π * x,
        where x is the corresponding feature value. This is followed by a chain of CNOT gates (connecting qubit 0→1, 1→2, …, 8→9).
      - For layers 4 and 8, each qubit undergoes an R_x rotation with an angle computed as (π/2) * x, followed by the same
        chain of CNOT gates. 
    
    The overall unitary transformation can be described as:
        |Φ(x)⟩ = (∏_{j=1}^{8} U^(j)) |0⟩^(⊗10),
    where for layers j ∈ {1,2,3,5,6,7}:
        U^(j) = (∏_{i=1}^{10} R_y(π * x_[10*(j-1)+i])) (∏_{i=1}^{9} CNOT(i, i+1)),
    and for layers j ∈ {4,8}:
        U^(j) = (∏_{i=1}^{10} R_x((π/2) * x_[10*(j-1)+i])) (∏_{i=1}^{9} CNOT(i, i+1)).
    
    Note:
      - The rotations use fixed, non-trainable parameters proportional to the input features.
      - It is assumed that the PCA-reduced inputs are normalized to ensure that the rotation angles fall within an effective
        operational range for NISQ devices.
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, 
                 rotation_scale_Ry: float = np.pi, rotation_scale_Rx: float = np.pi/2) -> None:
        """Initialize the Interleaved R_y-R_x Reuploading Chain Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            num_layers (int, optional): Total number of layers. Must be 8 as per the design. Default is 8.
            rotation_scale_Ry (float, optional): Scaling factor for R_y rotations (default: π).
            rotation_scale_Rx (float, optional): Scaling factor for R_x rotations (default: π/2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.rotation_scale_Ry: float = rotation_scale_Ry
        self.rotation_scale_Rx: float = rotation_scale_Rx
        # Total number of features required = num_layers * n_qubits, here 8*10 = 80 for a 10-qubit system
        self.total_features: int = self.n_qubits * self.num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved R_y-R_x Reuploading Chain Feature Map.

        The circuit is constructed layer by layer using the following rules:
          - For layers j = 1, 2, 3, 5, 6, and 7 (i.e., when j != 4 and j != 8), apply an R_y rotation on each qubit
            with angle = π * feature_value. 
          - For layers j = 4 and 8, apply an R_x rotation on each qubit with angle = (π/2) * feature_value.
          - After each layer, a chain of CNOT gates is applied to create global entanglement across the qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (total_features,), where total_features = num_layers * n_qubits.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        for layer in range(self.num_layers):
            # Compute the starting index for the current layer's features
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block = x[start_idx:end_idx]

            # Determine if the current layer uses R_y or R_x rotations.
            # Layers 4 and 8 (i.e., layer indices 3 and 7 in 0-indexed) use R_x rotations; the rest use R_y rotations.
            if (layer + 1) in {4, 8}:
                # R_x rotation layer with scaling factor π/2
                for qubit in range(self.n_qubits):
                    angle = self.rotation_scale_Rx * block[qubit]
                    qml.RX(phi=angle, wires=qubit)
            else:
                # R_y rotation layer with scaling factor π
                for qubit in range(self.n_qubits):
                    angle = self.rotation_scale_Ry * block[qubit]
                    qml.RY(phi=angle, wires=qubit)

            # Apply a chain of CNOT gates for entanglement: from qubit 0 to 1, 1 to 2, ..., (n_qubits-2) to (n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
