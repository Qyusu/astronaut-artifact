import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map implementing the Uniform R_y Reuploading Chain Feature Map.

    The circuit divides the 80-dimensional input vector into 8 sequential layers, where each layer uses
    a block of 10 features (one per qubit). For each layer:
      - An R_y rotation is applied on each qubit with the rotation angle set to π times the corresponding
        feature value (i.e. R_y(π * x_i)).
      - Immediately after these local rotations, a chain of CNOT gates is applied connecting qubit 0→1, 1→2, …, 8→9.

    The overall circuit is constructed by sequentially applying these 8 layers to the initial |0⟩^(⊗10) state.
    This design ensures a uniform reuploading of features and a consistent entangling pattern that supports
    the coherent accumulation of phase information across layers.

    Expected input vector length: 80 (i.e., 8 layers × 10 qubits per layer).
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, rotation_scale: float = np.pi) -> None:
        """Initialize the Uniform R_y Reuploading Chain Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            num_layers (int, optional): Number of sequential layers. Default is 8.
            rotation_scale (float, optional): Scaling factor for R_y rotations. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.rotation_scale: float = rotation_scale
        # Total expected features = num_layers * n_qubits (80 for 10 qubits and 8 layers)
        self.total_features: int = self.n_qubits * self.num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform R_y Reuploading Chain Feature Map.

        The circuit is built as follows:
          1. The input vector x (of length total_features) is divided into num_layers sequential blocks,
             each block corresponding to a layer and containing n_qubits features.
          2. For each layer, an R_y rotation is applied on every qubit with angle = rotation_scale * feature_value.
          3. Immediately after the local rotations, a chain of CNOT gates is applied connecting
             qubit 0 → 1, 1 → 2, ..., n_qubits-2 → n_qubits-1 to generate entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,), where total_features = num_layers * n_qubits.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data length must be {self.total_features}, but got {len(x)}.")

        # Iterate through each layer
        for layer in range(self.num_layers):
            # Determine the block of features for the current layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block = x[start_idx:end_idx]
            
            # Apply R_y rotations on each qubit with rotation angle = rotation_scale * feature value
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale * block[qubit]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a chain of CNOT gates: qubit 0 -> 1, 1 -> 2, ..., (n_qubits-2) -> (n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
