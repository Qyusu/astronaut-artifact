import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DecayingMultiLayerOverlapFeatureMap(BaseFeatureMap):
    """
    Decaying Multi-Layer Overlap Feature Map.

    This feature map uses an 80-dimensional PCA-reduced input that is divided into 8 segments (layers) of 10 features each.
    It begins by applying Hadamard gates to all qubits to create an unbiased superposition. In the first layer, 
    each qubit undergoes an R_y rotation with an angle equal to 2π times the corresponding feature, providing
    a direct encoding. In the second layer, the rotation angles are computed as a weighted sum of the current
    segment and the immediately preceding segment. The weights are obtained by normalizing [1, exp(-λ)], where λ
    is a fixed decay parameter. For layers 3 to 8, the rotation angles are determined by combining the current 
    segment with the two preceding segments, using normalized weights [1, exp(-λ), exp(-2λ)].
    After the rotations in layers 2 through 8, full pairwise controlled-Z (CZ) entanglement is applied to induce
    robust global correlations among qubits.

    Formula:
      U₁(x) = ∏_{i=1}^{10} R_y(2π x_i)
      U₂(x) = ∏_{i=1}^{10} R_y(2π [w_current*x_{10+i} + w_previous*x_{i}]) · (∏_{q<r} CZ_{q,r})
      U_j(x) = ∏_{i=1}^{10} R_y(2π [w_current*x_{10(j-1)+i} + w_immediate_prev*x_{10(j-2)+i} + w_prev_prev*x_{10(j-3)+i}]) · (∏_{q<r} CZ_{q,r}) for j ≥ 3

    Here, for layer 2, the normalization factor is Z₂ = 1 + exp(-λ) with weights:
      w_current = 1/Z₂, w_previous = exp(-λ)/Z₂,
    and for layers j ≥ 3, the normalization factor is Z₃ = 1 + exp(-λ) + exp(-2λ) with weights:
      w_current = 1/Z₃, w_immediate_prev = exp(-λ)/Z₃, w_prev_prev = exp(-2λ)/Z₃.

    Args:
        BaseFeatureMap: The base feature map class.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi, decay_param: float = 1.0) -> None:
        """
        Initialize the Decaying Multi-Layer Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (segments). Defaults to 8.
            rotation_multiplier (float, optional): Fixed scaling factor for the rotations. Defaults to 2π.
            decay_param (float, optional): Decay parameter λ determining the exponential decay of previous layers' influence. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.decay_param: float = decay_param

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Decaying Multi-Layer Overlap Feature Map.

        The 80-dimensional input x is partitioned into 'layers' segments of 'n_qubits' features each (80 = 10*8).
        The circuit applies Hadamard gates to all qubits to prepare an unbiased superposition. Then, for each layer:
          - For layer 1, apply R_y rotations with angle = rotation_multiplier * x[i].
          - For layer 2, compute each rotation angle as 2π multiplied by a weighted sum of the current segment
            and the previous segment using weights derived from [1, exp(-λ)].
          - For layers 3 to 8, compute each rotation angle as 2π multiplied by a weighted sum of the current segment
            and the two preceding segments using weights derived from [1, exp(-λ), exp(-2λ)].
          - For layers 2 and above, full pairwise CZ entanglement is applied after the rotations.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * layers, ). For 10 qubits and 8 layers, expected length is 80.
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")

        # Step 1: Apply Hadamard gates to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Process each layer
        for j in range(self.layers):
            base_index = j * self.n_qubits
            if j == 0:
                # Layer 1: direct encoding using the first segment
                for i in range(self.n_qubits):
                    angle: float = self.rotation_multiplier * x[base_index + i]
                    qml.RY(phi=angle, wires=[i])
                # No entanglement applied after the first layer
            elif j == 1:
                # Layer 2: weighted sum of current and previous segments
                # current segment: x[10:20], previous segment: x[0:10]
                weight_factor = np.exp(-self.decay_param)
                Z2 = 1.0 + weight_factor
                for i in range(self.n_qubits):
                    current_feature: float = x[base_index + i]           # from layer 2
                    previous_feature: float = x[i]                         # from layer 1
                    weighted_value: float = (1.0 * current_feature + weight_factor * previous_feature) / Z2
                    angle: float = self.rotation_multiplier * weighted_value
                    qml.RY(phi=angle, wires=[i])
                # Apply full pairwise CZ entanglement
                for q in range(self.n_qubits - 1):
                    for r in range(q + 1, self.n_qubits):
                        qml.CZ(wires=[q, r])
            else:
                # Layers 3 to 8: weighted sum of current, immediate previous, and previous previous segments
                # current segment: x[j*10: j*10+10]
                # immediate previous: x[(j-1)*10: (j-1)*10+10]
                # previous previous: x[(j-2)*10: (j-2)*10+10]
                weight_prev = np.exp(-self.decay_param)
                weight_prev_prev = np.exp(-2 * self.decay_param)
                Z3 = 1.0 + weight_prev + weight_prev_prev
                for i in range(self.n_qubits):
                    current_feature: float = x[base_index + i]
                    immediate_prev: float = x[(j - 1) * self.n_qubits + i]
                    prev_prev: float = x[(j - 2) * self.n_qubits + i]
                    weighted_value: float = (1.0 * current_feature + weight_prev * immediate_prev + weight_prev_prev * prev_prev) / Z3
                    angle: float = self.rotation_multiplier * weighted_value
                    qml.RY(phi=angle, wires=[i])
                # Apply full pairwise CZ entanglement
                for q in range(self.n_qubits - 1):
                    for r in range(q + 1, self.n_qubits):
                        qml.CZ(wires=[q, r])
