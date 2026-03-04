import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedContinuousTwoTermOverlapWithExponentialDecay(BaseFeatureMap):
    """
    Refined Continuous Two-Term Overlap with Exponential Decay Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into 8 segments of 10 features each.
    It begins by applying Hadamard gates on all qubits to initialize an unbiased superposition.

    For the first layer (j = 1), each feature is directly encoded via R_y rotations scaled by 2π.

    For every subsequent layer (j ≥ 2), the rotation angle for each qubit is computed as:

        angle = 2π * [ (x_current + λ' * x_previous) / (1 + λ') ],

    where x_current corresponds to the current segment and x_previous to the immediately preceding segment. The
    adaptive weight λ' is given by:

        λ' = exp(-γ * |σ_current - σ_previous|) * 0.5 * [ σ_current/(σ_current + σ_previous + ε) + ((r + 1)/2) ],

    with σ_current being the standard deviation of the current segment, σ_previous that of the previous segment,
    r the Pearson correlation coefficient between the two segments, γ a decay hyperparameter, and ε a small
    constant for numerical stability.

    After encoding each layer with R_y rotations, full pairwise CZ entanglement is applied to capture global
    correlations.

    Default parameters assume a 10-qubit simulator and an 80-dimensional input (8 layers × 10 features).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi,
                 gamma: float = 1.0, epsilon: float = 1e-8) -> None:
        """
        Initialize the Refined Continuous Two-Term Overlap with Exponential Decay Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Defaults to 10.
            layers (int, optional): Number of segments/layers. Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotation angles. Defaults to 2π.
            gamma (float, optional): Decay coefficient in the exponential term. Defaults to 1.0.
            epsilon (float, optional): Small constant to prevent division-by-zero. Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.rotation_multiplier = rotation_multiplier
        self.gamma = gamma
        self.epsilon = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Refined Continuous Two-Term Overlap with Exponential Decay Feature Map.

        The input x is expected to be a 1D numpy array of length (n_qubits * layers) (e.g., 80 for 10 qubits and 8 layers).
        The input is partitioned into 8 segments of 10 features each. Each segment is pre-processed by z-score normalization
        followed by min-max scaling to map the normalized values to the [0, 1] range.

        For layer 1, the features are directly encoded using R_y rotations with angles 2π * x.
        For layers j ≥ 2, the rotation for each qubit is computed as a weighted blend of the corresponding feature
        from the current segment and the immediately preceding segment:

            angle = 2π * [ (x_current + λ' * x_previous) / (1 + λ') ],

        where λ' = exp(-γ * |σ_current - σ_previous|) * 0.5 * [ σ_current/(σ_current + σ_previous + ε) + ((r + 1)/2) ],
        with σ_current and σ_previous being the standard deviations of the current and previous segments, and r being
        their Pearson correlation coefficient.

        After each layer's rotations, full pairwise CZ entanglement is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ).
        """
        expected_length = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Partition the input into segments and apply normalization to each segment
        segments = []
        for j in range(self.layers):
            start = j * self.n_qubits
            seg = x[start:start + self.n_qubits]
            mean_val = np.mean(seg)
            std_val = np.std(seg)
            if std_val == 0:
                std_val = 1.0
            seg_norm = (seg - mean_val) / (std_val + self.epsilon)
            seg_min = np.min(seg_norm)
            seg_max = np.max(seg_norm)
            range_val = seg_max - seg_min
            if range_val == 0:
                seg_scaled = np.zeros_like(seg_norm)
            else:
                seg_scaled = (seg_norm - seg_min) / (range_val + self.epsilon)
            segments.append(seg_scaled)

        # Apply Hadamard gates to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Layer 1: Direct encoding using the first segment (segments[0])
        for i in range(self.n_qubits):
            angle = self.rotation_multiplier * segments[0][i]
            qml.RY(phi=angle, wires=[i])

        # Full pairwise CZ entanglement after layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layers 2 to 8: Blend current segment with immediately preceding segment using exponential decay
        for j in range(1, self.layers):
            current_seg = segments[j]         # current segment (segment j)
            previous_seg = segments[j - 1]      # previous segment (segment j-1)
            sigma_current = np.std(current_seg)
            sigma_previous = np.std(previous_seg)
            # Compute Pearson correlation coefficient between current and previous segments
            corr_mat = np.corrcoef(current_seg, previous_seg)
            r_val = corr_mat[0, 1]
            if np.isnan(r_val):
                r_val = 0.0
            # Compute lambda prime (λ') as defined
            lambda_prime = np.exp(-self.gamma * abs(sigma_current - sigma_previous)) * 0.5 * (
                sigma_current / (sigma_current + sigma_previous + self.epsilon) + ((r_val + 1) / 2))
            
            for i in range(self.n_qubits):
                blended_value = (current_seg[i] + lambda_prime * previous_seg[i]) / (1 + lambda_prime)
                angle = self.rotation_multiplier * blended_value
                qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise CZ entanglement after each layer
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
