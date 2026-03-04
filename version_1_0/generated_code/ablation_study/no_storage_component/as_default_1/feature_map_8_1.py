import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicSelectiveOverlapFeatureMap(BaseFeatureMap):
    """
    Dynamic Selective Overlap Feature Map.

    This feature map first normalizes each segment of the 80-dimensional PCA-reduced input using a z-score
    normalization followed by a linear scaling to [0, 1]. This normalization ensures scale invariance and reliable
    computation of variances (σ_j) and Pearson correlations (r_{j,j-1}).

    The circuit begins by applying Hadamard gates to all qubits to prepare an unbiased superposition.
    The input vector is partitioned into 8 segments (layers) of 10 features each.

    For layer 1, the features are directly encoded using R_y rotations with angles defined as
        2π * (scaled feature value).

    For layer 2, the rotation angle for each qubit is computed as
        angle = 2π * [(1 - λ₂) * x_current + λ₂ * x_previous],
    where x_current comes from the second segment and x_previous from the first segment, while
        λ₂ = 0.5 * [σ₂/(σ₂ + σ₁ + ε) + ((r_{2,1} + 1)/2)],
    with σ₁, σ₂ being the standard deviations of the corresponding scaled segments,
    r_{2,1} their Pearson correlation, and ε a small constant for stability.

    For layers j ≥ 3, a fixed variance threshold T guides the overlap strategy. The rotation angle for each
    qubit is determined as follows:
      - If the variance σ_j of the current segment is greater than or equal to T (i.e. sufficient signal),
        then only the immediate previous segment is used:
            angle = 2π * [(1 - λ_j) * x_current + λ_j * x_previous]
      - If σ_j is below T (i.e. low variance, indicating a need for reinforcement), then a two-tier overlap is used:
            angle = 2π * [(1 - λ_j) * x_current + 0.7 * λ_j * x_previous + 0.3 * λ_j * x_preprevious]
    In both cases, the adaptive weight λ_j is computed as
            λ_j = 0.5 * [σ_j/(σ_j + σ_{j-1} + ε) + ((r_{j,j-1} + 1)/2)],
    where r_{j,j-1} is the Pearson correlation coefficient between the current and previous segments.

    After encoding each layer, full pairwise CZ entanglement is applied to capture global correlations among qubits.

    Default parameters are set for a 10-qubit simulator and an 80-dimensional input (8 layers × 10 features).
    The fixed variance threshold T and the stability constant ε can be tuned based on training data statistics.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi,
                 beta: float = 0.5, epsilon: float = 1e-8, T: float = 0.5) -> None:
        """
        Initialize the Dynamic Selective Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of segments/layers. Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotation angles (typically 2π). Defaults to 2π.
            beta (float, optional): Blending parameter (used in some hybrid weight computations). Defaults to 0.5.
            epsilon (float, optional): Small constant to prevent numerical instability. Defaults to 1e-8.
            T (float, optional): Variance threshold guiding the overlap strategy. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.rotation_multiplier = rotation_multiplier
        self.beta = beta
        self.epsilon = epsilon
        self.T = T

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dynamic Selective Overlap Feature Map.

        The input x is expected to be a 1D numpy array of length (n_qubits * layers) (e.g., 80 for 10 qubits and 8 layers).
        Each segment (of length n_qubits) is normalized via z-score normalization and then linearly scaled to [0, 1].

        Encoding is performed layer by layer:
          - Layer 1: Direct encoding using R_y(2π * scaled_feature).
          - Layer 2: Immediate overlap encoding using the current and previous segments with weight λ₂.
          - Layers j ≥ 3: If the variance of the current segment is above threshold T, then use only the immediate previous
            segment; otherwise, use a two-tier overlap with fixed decaying coefficients (0.7 and 0.3), both modulated by λ_j.
          - After each encoding layer, full pairwise CZ entanglement is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ), e.g., (80,).
        """
        expected_length = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Preprocess: Normalize and scale each segment
        segments = []
        for j in range(self.layers):
            start = j * self.n_qubits
            seg = x[start:start + self.n_qubits]
            mean_val = np.mean(seg)
            std_val = np.std(seg)
            if std_val == 0:
                std_val = 1.0  # avoid division by zero
            # Z-score normalization
            seg_norm = (seg - mean_val) / std_val
            # Linear scaling to [0, 1]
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

        # Layer 1: Direct encoding
        for i in range(self.n_qubits):
            angle = self.rotation_multiplier * segments[0][i]
            qml.RY(phi=angle, wires=[i])
        # Entanglement after layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layer 2: Immediate overlap encoding
        if self.layers >= 2:
            current_seg = segments[1]
            previous_seg = segments[0]
            sigma_current = np.std(current_seg)
            sigma_previous = np.std(previous_seg)
            r_val = np.corrcoef(current_seg, previous_seg)[0, 1]
            if np.isnan(r_val):
                r_val = 0.0
            lambda_val = 0.5 * ((sigma_current / (sigma_current + sigma_previous + self.epsilon)) + ((r_val + 1) / 2))
            for i in range(self.n_qubits):
                combined = (1 - lambda_val) * current_seg[i] + lambda_val * previous_seg[i]
                angle = self.rotation_multiplier * combined
                qml.RY(phi=angle, wires=[i])
            # Entanglement after layer 2
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])

        # Layers 3 to 8: Selective overlap encoding
        for j in range(2, self.layers):
            current_seg = segments[j]
            previous_seg = segments[j - 1]
            # For j>=3, we may need the segment from two layers earlier
            pre_previous_seg = segments[j - 2]
            sigma_current = np.std(current_seg)
            sigma_previous = np.std(previous_seg)
            r_val = np.corrcoef(current_seg, previous_seg)[0, 1]
            if np.isnan(r_val):
                r_val = 0.0
            lambda_val = 0.5 * ((sigma_current / (sigma_current + sigma_previous + self.epsilon)) + ((r_val + 1) / 2))
            # Determine encoding strategy based on variance threshold T
            if sigma_current >= self.T:
                # Use immediate previous segment only
                for i in range(self.n_qubits):
                    combined = (1 - lambda_val) * current_seg[i] + lambda_val * previous_seg[i]
                    angle = self.rotation_multiplier * combined
                    qml.RY(phi=angle, wires=[i])
            else:
                # Use two-tier overlap: combine current, previous, and pre-previous segments with fixed decaying coefficients
                for i in range(self.n_qubits):
                    combined = (1 - lambda_val) * current_seg[i] + 0.7 * lambda_val * previous_seg[i] + 0.3 * lambda_val * pre_previous_seg[i]
                    angle = self.rotation_multiplier * combined
                    qml.RY(phi=angle, wires=[i])
            # Entanglement after each layer
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
