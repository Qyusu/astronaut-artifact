import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class WeightedOverlapUniformFeatureMap(BaseFeatureMap):
    """
    Weighted Overlap Uniform Feature Map.

    In this feature map, the 80-dimensional PCA-reduced input is partitioned into 8 non-overlapping groups of 10 features.
    The circuit begins by applying Hadamard gates to all 10 qubits to create an unbiased, uniform superposition. In the
    first layer, each qubit is rotated about the Y-axis (R_y) with an angle of 2π times its normalized feature value.
    For subsequent layers (layers 2 through 8), each qubit's rotation angle is computed as 2π times a weighted sum of
    the current feature and the corresponding feature from the previous layer, using a fixed weight α (default 0.7) for
    the current feature and (1-α) for the previous feature. Each rotation layer is followed by a full pairwise
    entanglement via controlled-Z (CZ) gates between every pair of qubits to capture global correlations.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_q) [ (∏_{i=1}^{10} R_y(2π·x_{i})) · (∏_{q<r} CZ_{q,r}) ]
             ∏_{j=2}^{8} [ (∏_{i=1}^{10} R_y(α·2π·x_{10(j-1)+i} + (1-α)·2π·x_{10(j-2)+i})) · (∏_{q<r} CZ_{q,r}) ]
    where α ∈ (0, 1).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi, alpha: float = 0.7) -> None:
        """
        Initialize the Weighted Overlap Uniform Feature Map.

        Args:
            n_qubits (int, optional): The number of qubits. Defaults to 10.
            layers (int, optional): The number of layers (non-overlapping groups of features). Defaults to 8.
            rotation_multiplier (float, optional): Scaling constant for the rotation angles. Defaults to 2π.
            alpha (float, optional): Weight for the current layer feature in the weighted sum. The previous layer is weighted
                                     by (1 - alpha). Defaults to 0.7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Weighted Overlap Uniform Feature Map.

        The 80-dimensional input vector x is partitioned into 8 groups of 10 features.
        The circuit performs the following steps:
          1. Apply Hadamard gates to all qubits to create an unbiased, uniform superposition.
          2. For the first layer, apply R_y rotations on each qubit with angle = rotation_multiplier * x[i] for i in 0...9.
          3. Apply full pairwise entanglement using CZ gates.
          4. For each subsequent layer (j = 2 to 8):
             - For each qubit i, compute the rotation angle as:
                   angle = rotation_multiplier * (alpha * current_feature + (1 - alpha) * previous_feature)
               where current_feature = x[10*(j-1) + i] and previous_feature = x[10*(j-2) + i].
             - Apply an R_y rotation with the computed angle on qubit i.
             - Apply full pairwise entanglement using CZ gates.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * layers, ). For 10 qubits and 8 layers, the expected length is 80.
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")
        
        # Apply Hadamard gates to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])
        
        # Process the first layer
        for i in range(self.n_qubits):
            angle: float = self.rotation_multiplier * x[i]
            qml.RY(phi=angle, wires=[i])
        
        # Apply full pairwise entanglement with CZ gates after the first layer
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Process layers 2 through 8
        for layer in range(1, self.layers):
            current_start: int = layer * self.n_qubits          # start index for current layer
            prev_start: int = (layer - 1) * self.n_qubits         # start index for previous layer
            for i in range(self.n_qubits):
                current_feature: float = x[current_start + i]
                prev_feature: float = x[prev_start + i]
                weighted_value: float = self.alpha * current_feature + (1.0 - self.alpha) * prev_feature
                angle: float = self.rotation_multiplier * weighted_value
                qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise entanglement with CZ gates after each subsequent layer
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
