import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StatisticallySmoothedTwoTermOverlapFeatureMap(BaseFeatureMap):
    """
    Statistically Smoothed Two-Term Overlap Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into eight segments of 10 features each.
    It begins with a Hadamard initialization that places all qubits into an unbiased superposition.
    
    For the first layer (j = 1), each qubit is directly encoded with an R_y rotation scaled by 2π using the corresponding
    feature from the first segment.
    
    For layers j ≥ 2, each qubit’s rotation angle is computed as 2π times a linear combination of the feature from the
    current segment and the feature from the immediately preceding segment. The blending weight λ_j is computed as:

          λ_j = 0.5 * [ (σ_j / (σ_j + σ_{j-1} + ε)) + ((r_{j,j-1} + 1) / 2) ],

    where σ_j is the standard deviation of the current segment, σ_{j-1} is that of the previous segment, r_{j,j-1}
    is the Pearson correlation coefficient between the current and previous segments, and ε is a small constant for
    numerical stability.
    
    The rotation applied in layers j ≥ 2 is given by:

          R_y(2π * [ (1 - λ_j) * x_current + λ_j * x_previous ]),
          
    where x_current and x_previous denote the feature values of the current and previous segments, respectively.
    
    After each encoding layer, full pairwise CZ entanglement is applied to robustly capture global correlations among the qubits.
    
    Default parameters assume a 10-qubit simulator and an 80-dimensional input (8 layers × 10 features).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi, epsilon: float = 1e-8) -> None:
        """
        Initialize the Statistically Smoothed Two-Term Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of segments (layers). Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotation angles, typically set to 2π. Defaults to 2π.
            epsilon (float, optional): A small constant to ensure numerical stability. Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.rotation_multiplier = rotation_multiplier
        self.epsilon = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Statistically Smoothed Two-Term Overlap Feature Map.

        The input x is expected to be a 1D numpy array with length equal to n_qubits * layers (e.g., 80 for 10 qubits
        and 8 layers). The vector is partitioned into eight segments of 10 features each. No additional normalization
        is applied here, as it is assumed that the input is pre-processed (e.g., via PCA) and normalized as needed.

        Encoding is performed as follows:
          - Layer 1 (j = 1): For each qubit i (0 ≤ i < n_qubits), apply R_y(2π * x[i]).
          - For layers j ≥ 2: Let current_segment = x[ j*n_qubits : (j+1)*n_qubits ] and previous_segment = x[ (j-1)*n_qubits : j*n_qubits ].
            Compute the standard deviations σ_current and σ_previous, and the Pearson correlation coefficient r
            between the two segments. Then calculate

                λ_j = 0.5 * [ σ_current/(σ_current + σ_previous + ε) + ((r + 1)/2) ].

            For each qubit i, the rotation angle is determined as

                angle = 2π * [ (1 - λ_j) * current_segment[i] + λ_j * previous_segment[i] ].

          - After the rotation operations of each layer, full pairwise CZ entanglement is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ).
        """
        expected_length = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Layer 1: Direct encoding
        # Apply Hadamard gates on all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Encode first segment
        for i in range(self.n_qubits):
            angle = self.rotation_multiplier * x[i]
            qml.RY(phi=angle, wires=[i])

        # Apply full pairwise CZ entanglement after layer 1
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Layers 2 to 8: Two-term overlap encoding
        for j in range(1, self.layers):
            current_segment = x[j * self.n_qubits : (j + 1) * self.n_qubits]
            previous_segment = x[(j - 1) * self.n_qubits : j * self.n_qubits]
            sigma_current = np.std(current_segment)
            sigma_previous = np.std(previous_segment)
            corr_matrix = np.corrcoef(current_segment, previous_segment)
            r_val = corr_matrix[0, 1]
            if np.isnan(r_val):
                r_val = 0.0
            lambda_j = 0.5 * ((sigma_current / (sigma_current + sigma_previous + self.epsilon)) + ((r_val + 1) / 2))
            
            for i in range(self.n_qubits):
                blended_value = (1 - lambda_j) * current_segment[i] + lambda_j * previous_segment[i]
                angle = self.rotation_multiplier * blended_value
                qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise CZ entanglement after each layer
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
