import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerAdaptiveContinuousOverlapFeatureMap(BaseFeatureMap):
    """
    Layer-Adaptive Continuous Overlap Feature Map.

    This feature map encodes an 80-dimensional input (typically PCA-reduced) by partitioning it into 8
    segments of 10 features each. It begins by applying Hadamard gates on all qubits to create an unbiased
    superposition. 

    For the first layer (j = 1), each feature is directly encoded via R_y rotations scaled by 2π.

    For the second layer (j = 2), the rotation angle for each qubit is computed using a two-term overlap
    between the current segment and the immediately preceding segment. Specifically, the angle is
      2π * [ (1/(1+λ₂)) · x_current + (λ₂/(1+λ₂)) · x_previous ],
    where x_current (from segment 2) and x_previous (from segment 1) are used, and the layer-adaptive weight
      λ₂ = 0.5 * [ σ₂/(σ₂+σ₁+ε) + ((r₍2,1₎+1)/2) ].

    For layers j ≥ 3, the encoding integrates three segments: the current segment, the immediate previous segment,
    and the segment from two layers earlier. The rotation angle is computed as
      2π * [ (1/S_j) · x_current + (β_j·D₁/S_j) · x_immediate + (((1-β_j)·D₂)/S_j) · x_second ],
    where the adaptive parameters are defined as follows:
      β_j = 0.5 * [ σ_j/(σ_j+σ₍j-1₎+ε) + ((r₍j,j-1₎+1)/2) ],
      D₁ = exp( -γ * (|σ_j - σ₍j-1₎|/(σ_j + σ₍j-1₎ + ε)) ),
      D₂ = exp( -γ * (|σ_j - σ₍j-2₎|/(σ_j + σ₍j-2₎ + ε)) ),
      and S_j = 1 + β_j·D₁ + (1-β_j)·D₂.

    Each encoding layer (including layers 2 and above) is followed by full pairwise CZ entanglement to
    capture robust global correlations.

    Hyperparameters:
      - rotation_multiplier: scaling factor for rotation angles (default: 2π)
      - gamma: decay coefficient used in computing the decay factors D₁ and D₂ (default: 1.0)
      - epsilon: small constant to avoid division by zero (default: 1e-8)
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi,
                 gamma: float = 1.0, epsilon: float = 1e-8) -> None:
        """
        Initialize the Layer-Adaptive Continuous Overlap Feature Map.

        Args:
            n_qubits (int): Number of qubits. Defaults to 10.
            layers (int): Number of segments (layers). Defaults to 8.
            rotation_multiplier (float): Scaling factor for rotation angles. Defaults to 2π.
            gamma (float): Decay coefficient for the adaptive weighting. Defaults to 1.0.
            epsilon (float): Small constant to prevent division by zero. Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.rotation_multiplier = rotation_multiplier
        self.gamma = gamma
        self.epsilon = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Layer-Adaptive Continuous Overlap Feature Map.

        The input x is assumed to be a 1D numpy array of length (n_qubits * layers) (e.g., 80 for 10 qubits and 8 layers).
        It is partitioned into 8 segments of 10 features each. The circuit applies Hadamard gates, followed by a layer-wise
        encoding scheme and full pairwise CZ entanglement after each layer.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ).
        """
        expected_length = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Apply Hadamard gates to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Layer 1: Direct encoding from the first segment (segment 0)
        segment_1 = x[0:self.n_qubits]
        for i in range(self.n_qubits):
            angle = self.rotation_multiplier * segment_1[i]
            qml.RY(phi=angle, wires=[i])
        # Apply full pairwise CZ entanglement after layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layer 2: Overlap encoding between segment 1 and segment 0
        current_seg = x[self.n_qubits:2 * self.n_qubits]  # segment 1 (j=2)
        previous_seg = segment_1  # segment 0
        sigma_current = np.std(current_seg)
        sigma_previous = np.std(previous_seg)
        r_val = np.corrcoef(current_seg, previous_seg)[0, 1]
        if np.isnan(r_val):
            r_val = 0.0
        lambda_2 = 0.5 * ((sigma_current / (sigma_current + sigma_previous + self.epsilon)) + ((r_val + 1) / 2))
        
        for i in range(self.n_qubits):
            weighted_value = (1 / (1 + lambda_2)) * current_seg[i] + (lambda_2 / (1 + lambda_2)) * previous_seg[i]
            angle = self.rotation_multiplier * weighted_value
            qml.RY(phi=angle, wires=[i])
        # Apply full pairwise CZ entanglement after layer 2
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layers 3 to 8: Encoding with three segments (current, immediate previous, and second previous)
        for j in range(2, self.layers):
            # Define segments for layer j+1 (0-indexed j corresponds to layer j+1):
            # current_seg: segment j, immediate_prev: segment j-1, second_prev: segment j-2
            current_seg = x[j * self.n_qubits : (j + 1) * self.n_qubits]
            immediate_prev = x[(j - 1) * self.n_qubits : j * self.n_qubits]
            second_prev = x[(j - 2) * self.n_qubits : (j - 1) * self.n_qubits]
            
            sigma_current = np.std(current_seg)
            sigma_immediate = np.std(immediate_prev)
            sigma_second = np.std(second_prev)
            r_val = np.corrcoef(current_seg, immediate_prev)[0, 1]
            if np.isnan(r_val):
                r_val = 0.0
            beta_j = 0.5 * ((sigma_current / (sigma_current + sigma_immediate + self.epsilon)) + ((r_val + 1) / 2))
            
            D1 = np.exp(-self.gamma * (abs(sigma_current - sigma_immediate) / (sigma_current + sigma_immediate + self.epsilon)))
            D2 = np.exp(-self.gamma * (abs(sigma_current - sigma_second) / (sigma_current + sigma_second + self.epsilon)))
            S_j = 1 + beta_j * D1 + (1 - beta_j) * D2
            
            for i in range(self.n_qubits):
                weighted_value = (1 / S_j) * current_seg[i] + ((beta_j * D1) / S_j) * immediate_prev[i] + (((1 - beta_j) * D2) / S_j) * second_prev[i]
                angle = self.rotation_multiplier * weighted_value
                qml.RY(phi=angle, wires=[i])
            # Apply full pairwise CZ entanglement after each layer
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
