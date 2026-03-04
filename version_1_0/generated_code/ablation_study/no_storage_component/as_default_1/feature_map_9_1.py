import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerAdaptiveContinuousOverlapFeatureMap(BaseFeatureMap):
    """
    Layer-Adaptive Continuous Overlap Feature Map.

    This feature map encodes an 80-dimensional input (typically PCA-reduced) by partitioning it into 8 segments
    of 10 features each. It begins by applying Hadamard gates on all qubits to prepare an unbiased superposition.
    Each segment is pre-processed by a z-score normalization followed by a linear scaling to [0, 1] to ensure that
    subsequent R_y rotations (scaled by 2π) operate within an optimal range.

    For the first layer (j = 1), each feature from the first segment is directly encoded onto its corresponding
    qubit using an R_y rotation with angle 2π · x, where x is the normalized feature value.

    For every subsequent layer (j ≥ 2), the rotation angle for each qubit is computed as 2π times a weighted sum
    of the feature in the current segment and the corresponding feature from the immediately preceding segment.
    Specifically, for layer j (with j ≥ 2), the angle is computed as:

        angle = 2π * [ (1 - λ_j) * x_current + λ_j * x_previous ],

    where x_current and x_previous denote the normalized features from segments j and j-1 respectively, and the
    blending weight λ_j is given by:

        λ_j = 0.5 * [ (σ_j / (σ_j + σ_{j-1} + ε)) + ((r_{j,j-1} + 1) / 2) ],

    with σ_j representing the standard deviation of the current segment, r_{j,j-1} the Pearson correlation
    coefficient between the current and previous segments, and ε a small constant for numerical stability.

    After encoding each layer, full pairwise CZ entanglement is applied to robustly capture global correlations.

    Default parameters assume a 10-qubit simulator and an 80-dimensional input (8 layers × 10 features).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi,
                 epsilon: float = 1e-8) -> None:
        """
        Initialize the Layer-Adaptive Continuous Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of segments/layers. Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for the rotation angles. Defaults to 2π.
            epsilon (float, optional): Small constant to avoid division by zero. Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.rotation_multiplier = rotation_multiplier
        self.epsilon = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Layer-Adaptive Continuous Overlap Feature Map.

        The input x must be a 1D numpy array of length (n_qubits * layers) (e.g., 80 for 10 qubits and 8 layers).
        The input is partitioned into 8 segments of 10 features each. Each segment is normalized via z-score
        normalization and then linearly scaled to the [0, 1] range.

        Encoding is performed layer by layer:
          - For layer 1, each normalized feature in the first segment is directly encoded using R_y(2π * x).
          - For each subsequent layer (j ≥ 2), the rotation angle for each qubit is computed as:
                2π * [ (1 - λ_j) * x_current + λ_j * x_previous ],
            where λ_j = 0.5 * [ (σ_j / (σ_j + σ_{j-1} + ε)) + ((r + 1) / 2) ],
            with σ_j the standard deviation of the current segment and r the Pearson correlation
            coefficient between the current and previous segments.
          - After each layer, full pairwise CZ entanglement is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, )
        """
        expected_length = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Pre-process: partition x into segments and normalize each segment
        segments = []
        for j in range(self.layers):
            start = j * self.n_qubits
            seg = x[start:start + self.n_qubits]
            mean_val = np.mean(seg)
            std_val = np.std(seg)
            if std_val == 0:
                std_val = 1.0
            # Z-score normalization
            seg_norm = (seg - mean_val) / (std_val + self.epsilon)
            # Min-max scaling to [0, 1]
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

        # Layer 1: Direct encoding from the first segment (segment 0)
        for i in range(self.n_qubits):
            angle = self.rotation_multiplier * segments[0][i]
            qml.RY(phi=angle, wires=[i])

        # Apply full pairwise CZ entanglement after layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # For layers 2 to 8
        for j in range(1, self.layers):
            current_seg = segments[j]
            previous_seg = segments[j - 1]
            sigma_current = np.std(current_seg)
            sigma_previous = np.std(previous_seg)
            corr_matrix = np.corrcoef(current_seg, previous_seg)
            r_val = corr_matrix[0, 1]
            if np.isnan(r_val):
                r_val = 0.0
            lambda_val = 0.5 * ((sigma_current / (sigma_current + sigma_previous + self.epsilon)) + ((r_val + 1) / 2))
            
            for i in range(self.n_qubits):
                blended = (1 - lambda_val) * current_seg[i] + lambda_val * previous_seg[i]
                angle = self.rotation_multiplier * blended
                qml.RY(phi=angle, wires=[i])

            # Apply full pairwise CZ entanglement after each layer
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
