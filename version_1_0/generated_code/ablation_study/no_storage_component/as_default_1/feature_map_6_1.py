import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedImmediateOverlapFeatureMap(BaseFeatureMap):
    """
    Optimized Immediate Overlap Feature Map.

    This feature map embeds an 80-dimensional, PCA-reduced input into a quantum state via a linear encoding
    method using fixed (non-trainable) weights that are statistically derived. It starts by applying Hadamard
    gates across all qubits to prepare an equal superposition. The input is divided into 8 equal segments of 10
    features each.

    In the first layer (segment 1), each qubit is encoded with an R_y rotation using an angle of
      2π · x,
    where x is a feature value. For layers 2 through 8, the rotation angle for each qubit is computed as:
      2π · [λ · x_current + (1 - λ) · x_previous],
    where x_current is the feature from the current segment, x_previous is the corresponding feature from the
    immediately preceding segment, and the weight λ is given by
      λ = σ_current / (σ_current + σ_previous + ε),
    with σ_current and σ_previous being the standard deviations of the current and previous segments, 
    respectively, and ε a small constant to avoid division by zero.

    Each layer is followed by full pairwise controlled-Z (CZ) entanglement to capture global correlations among
    the qubits.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_q) ∏_{j=1}^{8} U_j(x),
    where
      U₁(x) = [∏_{i=1}^{10} R_y(2π · x_i)] · (∏_{q<r} CZ_{q,r}),
      U_j(x) = [∏_{i=1}^{10} R_y(2π · (λ_j · x_{10(j-1)+i} + (1-λ_j) · x_{10(j-2)+i}))] · (∏_{q<r} CZ_{q,r})  for j ≥ 2,
    with λ_j = σ_j/(σ_j + σ_{j-1} + ε).

    Args:
        BaseFeatureMap: Base class for feature maps.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi, epsilon: float = 1e-8) -> None:
        """
        Initialize the Optimized Immediate Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (equal segments). Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for the rotation angles. Defaults to 2π.
            epsilon (float, optional): Small constant to avoid division by zero. Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Immediate Overlap Feature Map.

        The input x is expected to be a normalized 80-dimensional vector (for 10 qubits and 8 layers).
        The encoding procedure is as follows:
          1. Apply Hadamard gates to all qubits to prepare an equal superposition.
          2. For layer 1 (first segment of 10 features):
             - For each qubit i, apply R_y(rotation_multiplier * x[i]).
             - Apply full pairwise CZ entanglement.
          3. For layers 2 through 8 (segments 2 to 8):
             - For each layer j (j from 2 to 8):
                 * Let current_segment = x[10*(j-1) : 10*(j-1) + 10]
                 * Let previous_segment = x[10*(j-2) : 10*(j-2) + 10]
                 * Compute σ_current = std(current_segment) and σ_previous = std(previous_segment).
                 * Compute λ = σ_current / (σ_current + σ_previous + epsilon).
                 * For each qubit i, apply R_y(rotation_multiplier * [λ * current_segment[i] + (1-λ) * previous_segment[i]]).
                 * Apply full pairwise CZ entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ) i.e., (80,) for default settings.
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Step 1: Apply Hadamard gates to all qubits to create an unbiased superposition
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Layer 1: Direct encoding
        for i in range(self.n_qubits):
            angle: float = self.rotation_multiplier * x[i]
            qml.RY(phi=angle, wires=[i])
        
        # Apply full pairwise entanglement for layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layers 2 through 8: Immediate overlap encoding
        for j in range(1, self.layers):
            current_start: int = j * self.n_qubits
            previous_start: int = (j - 1) * self.n_qubits

            current_segment = x[current_start: current_start + self.n_qubits]
            previous_segment = x[previous_start: previous_start + self.n_qubits]

            sigma_current: float = np.std(current_segment)
            sigma_previous: float = np.std(previous_segment)
            lambda_j: float = sigma_current / (sigma_current + sigma_previous + self.epsilon)

            for i in range(self.n_qubits):
                combined_feature: float = lambda_j * current_segment[i] + (1 - lambda_j) * previous_segment[i]
                angle: float = self.rotation_multiplier * combined_feature
                qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise entanglement for layers 2 and above
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
