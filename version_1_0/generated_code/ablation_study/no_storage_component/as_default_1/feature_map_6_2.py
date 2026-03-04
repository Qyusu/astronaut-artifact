import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CorrelationInformedImmediateOverlapFeatureMap(BaseFeatureMap):
    """
    Correlation-Informed Immediate Overlap Feature Map.

    This feature map embeds an 80-dimensional, PCA-reduced input into a quantum state using a non-trainable linear
    encoding scheme based on statistical correlations. Initially, Hadamard gates are applied to all qubits to
    prepare an unbiased superposition. The input is partitioned into 8 segments (layers) of 10 features each.

    In the first layer, each qubit is rotated via an R_y gate with an angle equal to 2π times the corresponding
    feature value. For layers 2 to 8, the rotation angle for each qubit is determined by a weighted sum of the
    corresponding feature in the current segment and that in the immediately preceding segment. The weight
    λ_j is computed from the Pearson correlation between the current and previous segments according to
      λ_j = (r_j + 1) / 2,
    where r_j is the Pearson correlation coefficient between the two 10-dimensional segments. This adjusts
    the contributions of current and previous features based on their correlation. After the rotations, full
    pairwise CZ entanglement is applied to capture global correlations.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_q) ∏_{j=1}^{8} U_j(x),
      with
        U₁(x) = [∏_{i=1}^{10} R_y(2π·x_i)] · (∏_{q<r} CZ_{q,r}),
        U_j(x) = [∏_{i=1}^{10} R_y(2π·(λ_j·x_{10(j-1)+i} + (1-λ_j)·x_{10(j-2)+i}))] · (∏_{q<r} CZ_{q,r}) for j ≥ 2,
      where λ_j = (r_j + 1) / 2 and r_j is the Pearson correlation between the current and previous segments.

    Args:
        BaseFeatureMap: Base class for quantum feature maps.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi, epsilon: float = 1e-8) -> None:
        """
        Initialize the Correlation-Informed Immediate Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (segments). Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotation angles. Defaults to 2π.
            epsilon (float, optional): Small constant to safeguard against division by zero in correlation computations.
                                       Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Correlation-Informed Immediate Overlap Feature Map.

        The input x is expected to be a normalized vector of length (n_qubits * layers), i.e., 80 for 10 qubits and 8 layers.
        The encoding procedure is as follows:
          1. Apply Hadamard gates to all qubits to create an unbiased superposition.
          2. For layer 1 (features 0 to 9):
             - For each qubit i, apply R_y with angle = rotation_multiplier * x[i].
             - Apply full pairwise CZ entanglement.
          3. For layers j = 2 to 8:
             - Define current_segment as x[10*(j) : 10*(j)+10] and previous_segment as x[10*(j-1) : 10*(j-1)+10].
             - Compute the Pearson correlation coefficient r between current_segment and previous_segment using
               np.corrcoef. If r is NaN (e.g. due to zero variance), set r to 0.
             - Set λ = (r + 1) / 2.
             - For each qubit i, apply R_y with angle = rotation_multiplier * [λ * current_segment[i] + (1 - λ) * previous_segment[i]].
             - Apply full pairwise CZ entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ); e.g., (80,) for default settings.
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")

        # Step 1: Apply Hadamard gates to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Layer 1: Direct encoding
        for i in range(self.n_qubits):
            angle: float = self.rotation_multiplier * x[i]
            qml.RY(phi=angle, wires=[i])

        # Apply full pairwise CZ entanglement for layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layers 2 to 8: Correlation-Informed Immediate Overlap Encoding
        for j in range(1, self.layers):
            current_start: int = j * self.n_qubits
            previous_start: int = (j - 1) * self.n_qubits
            current_segment = x[current_start: current_start + self.n_qubits]
            previous_segment = x[previous_start: previous_start + self.n_qubits]

            # Compute Pearson correlation coefficient between current and previous segments
            corr_matrix = np.corrcoef(current_segment, previous_segment)
            r = corr_matrix[0, 1]
            if np.isnan(r):
                r = 0.0
            lambda_j: float = (r + 1) / 2.0

            # Apply rotations: weighted sum of current and previous segment features
            for i in range(self.n_qubits):
                combined_feature: float = lambda_j * current_segment[i] + (1 - lambda_j) * previous_segment[i]
                angle: float = self.rotation_multiplier * combined_feature
                qml.RY(phi=angle, wires=[i])

            # Apply full pairwise CZ entanglement
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
