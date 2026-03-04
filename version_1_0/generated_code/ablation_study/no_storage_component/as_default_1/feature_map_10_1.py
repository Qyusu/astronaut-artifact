import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedTwoTermOverlapFeatureMap(BaseFeatureMap):
    """
    Fixed Two-Term Overlap Feature Map.

    This feature map encodes an 80-dimensional input (e.g., PCA-reduced MNIST data) on a quantum circuit utilizing 10 qubits.
    The input is partitioned into 8 segments of 10 features each.

    The circuit begins by applying Hadamard gates to all qubits to produce an unbiased superposition.

    - For the first layer (j = 1), each feature in the first segment is directly encoded using R_y rotations with angles
      given by 2π multiplied by the feature value.

    - For layers j ≥ 2, a fixed blending parameter λ = 0.5 is used so that the rotation angle for each qubit is computed as 
      2π times the linear combination: 0.5 * x_current + 0.5 * x_previous, where x_current is the feature from the current
      segment and x_previous is the corresponding feature from the immediately preceding segment.

    After each layer's rotations, full pairwise CZ entanglement is applied to capture global correlations among qubits.

    This non-trainable, fixed-weight encoding strategy provides a balanced influence of consecutive segments on the quantum state.

    Args:
        BaseFeatureMap: The base class for quantum feature maps.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi) -> None:
        """
        Initialize the Fixed Two-Term Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of segments (layers). Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.rotation_multiplier = rotation_multiplier
        # Fixed blending parameter λ is set to 0.5
        self.fixed_lambda = 0.5

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Fixed Two-Term Overlap Feature Map.

        The input x is expected to be a 1D NumPy array with shape (n_qubits * layers, ) (i.e., 80 for 10 qubits and 8 layers).
        The encoding procedure is as follows:
          1. Apply Hadamard gates to all qubits to initialize an unbiased superposition.
          2. For layer 1 (j = 1), directly encode the first segment's features via R_y rotations:
                angle = 2π * x_i, for i = 0, ..., 9.
          3. For each subsequent layer j (j ≥ 2), compute for each qubit i the rotation angle as:
                angle = 2π * [ 0.5 * x_{current}[i] + 0.5 * x_{previous}[i] ],
             where x_{current} is taken from the current segment and x_{previous} from the immediately preceding segment.
          4. After each layer, apply full pairwise CZ entanglement on the 10 qubits.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * layers, ).
        """
        expected_length = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")

        # Layer 1: Apply Hadamard gates and direct encoding
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Direct encoding for layer 1 using the first segment (indices 0 to n_qubits-1)
        for i in range(self.n_qubits):
            angle = self.rotation_multiplier * x[i]
            qml.RY(phi=angle, wires=[i])
        
        # Apply full pairwise CZ entanglement after layer 1
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Layers 2 to 8: Overlap encoding with fixed weights
        for layer in range(1, self.layers):
            # Compute indices for the current and previous segments
            current_start = layer * self.n_qubits
            previous_start = (layer - 1) * self.n_qubits
            current_segment = x[current_start : current_start + self.n_qubits]
            previous_segment = x[previous_start : previous_start + self.n_qubits]
            
            for i in range(self.n_qubits):
                blended_value = (self.fixed_lambda * previous_segment[i] + (1 - self.fixed_lambda) * current_segment[i])
                # Note: With fixed_lambda = 0.5, this is the average of current and previous features
                angle = self.rotation_multiplier * blended_value
                qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise CZ entanglement after each layer
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
