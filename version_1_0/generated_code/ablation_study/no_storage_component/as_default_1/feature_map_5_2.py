import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StatisticallyAdjustedMultiLayerWeightedFeatureMap(BaseFeatureMap):
    """
    Statistically Adjusted Multi-Layer Weighted Feature Map.

    This feature map begins by applying Hadamard gates to all qubits to prepare an equal superposition.
    The 80 normalized features are partitioned into 8 segments (layers) of 10 features each.
    
    For layer 1, each qubit is encoded via an R_y rotation with an angle equal to 2π * x,
    where x is the feature value from the first segment.
    
    For layer 2, each qubit’s rotation angle is computed as
      2π * [ w0^(2) * x_current + w1^(2) * x_previous ],
    where x_current comes from the second segment and x_previous from the first segment.
    The weights for layer 2 are defined as:
      w0^(2) = σ₂ / (σ₂ + σ₁)  and  w1^(2) = σ₁ / (σ₂ + σ₁),
    using the standard deviations (σ) of the respective segments.
    
    For layers 3 to 8, the rotation angle for each qubit is computed as
      2π * [ w0^(j) * x_current + w1^(j) * x_previous + w2^(j) * x_pre_previous ],
    where x_current comes from the current segment, x_previous from the immediately preceding segment,
    and x_pre_previous from the segment before that. The weights are defined as:
      w0^(j) = σ_j / S_j,  w1^(j) = σ_(j-1) / S_j,  w2^(j) = σ_(j-2) / S_j,
    with S_j = σ_j + σ_(j-1) + σ_(j-2).
    
    After layers 2 and above the rotations are followed by a full pairwise entanglement using controlled-Z (CZ) gates
    between every pair of qubits, which helps capture global correlations.
    
    Note: Layer indexing is based on the order of the segments in the input vector. The input x is assumed to be
    pre-normalized and of length n_qubits * layers (80 for 10 qubits and 8 layers).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi) -> None:
        """
        Initialize the Statistically Adjusted Multi-Layer Weighted Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (segments). Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotations. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Statistically Adjusted Multi-Layer Weighted Feature Map.

        The input vector x is assumed to have a length of (n_qubits * layers) (e.g., 80 for 10 qubits and 8 layers).
        The circuit applies Hadamard gates to all qubits, then sequentially encodes the segments as follows:
          - Layer 1 (first 10 features): Direct encoding with R_y(2π * x).
          - Layer 2 (features 11-20): R_y rotations with angles computed as
                2π * [ (σ₂/(σ₂+σ₁)) * x_current + (σ₁/(σ₂+σ₁)) * x_previous ],
            where x_current is from segment 2 and x_previous from segment 1.
          - Layers 3 to 8: For layer j (j >= 3), R_y rotations with angles computed as
                2π * [ (σ_j/(S_j)) * x_current + (σ_(j-1)/(S_j)) * x_previous + (σ_(j-2)/(S_j)) * x_pre_previous ],
            with S_j = σ_j + σ_(j-1) + σ_(j-2), where x_current, x_previous, and x_pre_previous are
            taken from segments j, j-1, and j-2 respectively.
        For layers 2 and above, full pairwise CZ entanglement is applied after the rotations.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * layers, ).
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gates to all qubits to prepare an equal superposition
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])
        
        # Layer 1: Direct encoding using the first segment (features 0 to n_qubits-1)
        for i in range(self.n_qubits):
            angle: float = self.rotation_multiplier * x[i]
            qml.RY(phi=angle, wires=[i])
        
        # Layers 2 to 8
        for j in range(1, self.layers):
            base_index = j * self.n_qubits
            if j == 1:
                # Layer 2: Use current segment (features n_qubits to 2*n_qubits - 1) and previous segment (features 0 to n_qubits - 1)
                current_segment = x[base_index: base_index + self.n_qubits]
                previous_segment = x[0: self.n_qubits]
                sigma_current = np.std(current_segment)
                sigma_previous = np.std(previous_segment)
                denominator = sigma_current + sigma_previous
                if denominator == 0:
                    w_current = 0.5
                    w_previous = 0.5
                else:
                    w_current = sigma_current / denominator
                    w_previous = sigma_previous / denominator
                for i in range(self.n_qubits):
                    weighted_value = w_current * current_segment[i] + w_previous * previous_segment[i]
                    angle: float = self.rotation_multiplier * weighted_value
                    qml.RY(phi=angle, wires=[i])
            else:
                # Layers 3 to 8: Use current, previous, and pre-previous segments
                current_segment = x[base_index: base_index + self.n_qubits]
                previous_segment = x[base_index - self.n_qubits: base_index]
                pre_previous_segment = x[base_index - 2 * self.n_qubits: base_index - self.n_qubits]
                sigma_current = np.std(current_segment)
                sigma_previous = np.std(previous_segment)
                sigma_preprev = np.std(pre_previous_segment)
                S = sigma_current + sigma_previous + sigma_preprev
                if S == 0:
                    w_current = w_previous = w_preprev = 1.0 / 3.0
                else:
                    w_current = sigma_current / S
                    w_previous = sigma_previous / S
                    w_preprev = sigma_preprev / S
                for i in range(self.n_qubits):
                    weighted_value = (w_current * current_segment[i] +
                                      w_previous * previous_segment[i] +
                                      w_preprev * pre_previous_segment[i])
                    angle: float = self.rotation_multiplier * weighted_value
                    qml.RY(phi=angle, wires=[i])
            
            # For layers 2 and above, apply full pairwise entanglement using CZ gates
            if j >= 1:
                for q in range(self.n_qubits - 1):
                    for r in range(q + 1, self.n_qubits):
                        qml.CZ(wires=[q, r])
