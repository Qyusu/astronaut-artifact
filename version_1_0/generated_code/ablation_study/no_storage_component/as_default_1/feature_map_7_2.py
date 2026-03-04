import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedHybridTwoTierOverlapFeatureMap(BaseFeatureMap):
    """
    Simplified Hybrid Two-Tier Overlap Feature Map.

    This feature map prepares an unbiased superposition with Hadamard gates on all qubits and encodes an 80-dimensional
    PCA-reduced input (divided into 8 segments of 10 features each) into a quantum state.

    For layer 1 (j = 1), each qubit is directly encoded by applying an R_y rotation with angle 2π · x.
    
    For layer 2, each qubit’s rotation angle is computed as 2π · [ (1 - λ₂) · x_current + λ₂ · x_previous ], 
    where x_current is from the second segment and x_previous is from the first segment, and the weight
      λ₂ = β · (σ₂/(σ₂ + σ₁ + ε)) + (1 - β) · ((r + 1) / 2)
    with r being the Pearson correlation coefficient between the two segments, σ₁ and σ₂ their standard deviations, 
    β a fixed blending parameter, and ε a small constant for stability.
    
    For layers j ≥ 3, the rotation angle is computed as 2π multiplied by a two-tier overlap combination:
      2π · [ (1 - λ_j) · x_current + 0.7·λ_j · x_previous + 0.3·λ_j · x_preprevious ],
    where x_current, x_previous, and x_preprevious are the features from the current, immediately preceding, 
    and two layers earlier segments respectively, and
      λ_j = β · (σ_j/(σ_j + σ_(j-1) + ε)) + (1 - β) · ((r + 1) / 2).
    
    After each layer’s rotations, full pairwise controlled-Z (CZ) entanglement is applied to capture global correlations.

    Default parameters are set for a 10-qubit simulator with an 80-dimensional input (8 layers × 10 features).
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi,
                 beta: float = 0.5, epsilon: float = 1e-8) -> None:
        """
        Initialize the Simplified Hybrid Two-Tier Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of segments/layers. Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotation angles. Defaults to 2π.
            beta (float, optional): Blending parameter for hybrid weight calculation. Defaults to 0.5.
            epsilon (float, optional): Small constant to avoid division by zero. Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.beta: float = beta
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Simplified Hybrid Two-Tier Overlap Feature Map.

        The input vector x must have length n_qubits * layers (e.g. 80 for 10 qubits and 8 layers).
        The encoding proceeds in layers as follows:
          - Layer 1: Direct encoding using R_y(2π · x) on the first segment (features 0-9).
          - Layer 2: Immediate overlap encoding using a weighted sum of segment 2 and segment 1 with weight λ₂:
                angle = 2π · [ (1 - λ₂) · x_(10:20) + λ₂ · x_(0:10) ].
          - Layers j (j ≥ 3): Two-tier overlap encoding using segments j, j-1, and j-2 with weight λ_j:
                angle = 2π · [ (1 - λ_j) · x_current + 0.7·λ_j · x_previous + 0.3·λ_j · x_preprevious ].
          - After each layer, apply full pairwise CZ entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ).
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}")

        # Apply Hadamard gates to all qubits to create an unbiased superposition
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Layer 1: Direct encoding from the first segment
        for i in range(self.n_qubits):
            angle: float = self.rotation_multiplier * x[i]
            qml.RY(phi=angle, wires=[i])

        # Full pairwise CZ entanglement after Layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layer 2: Immediate overlap encoding
        # current segment (layer 2): features from index n_qubits to 2*n_qubits - 1
        # previous segment (layer 1): features from index 0 to n_qubits - 1
        current_segment = x[self.n_qubits:2 * self.n_qubits]
        previous_segment = x[0:self.n_qubits]
        sigma_current = np.std(current_segment)
        sigma_previous = np.std(previous_segment)
        r_val = np.corrcoef(current_segment, previous_segment)[0, 1]
        if np.isnan(r_val):
            r_val = 0.0
        lambda_val = self.beta * (sigma_current / (sigma_current + sigma_previous + self.epsilon)) \
                     + (1 - self.beta) * ((r_val + 1) / 2)
        for i in range(self.n_qubits):
            combined = (1 - lambda_val) * current_segment[i] + lambda_val * previous_segment[i]
            angle = self.rotation_multiplier * combined
            qml.RY(phi=angle, wires=[i])

        # Apply full pairwise CZ entanglement after Layer 2
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])

        # Layers 3 to 8: Two-tier overlap encoding
        for j in range(2, self.layers):
            # For layer j+1 (j is 0-indexed; so j=2 corresponds to Layer 3, etc.)
            current_segment = x[j * self.n_qubits : (j + 1) * self.n_qubits]
            previous_segment = x[(j - 1) * self.n_qubits : j * self.n_qubits]
            pre_previous_segment = x[(j - 2) * self.n_qubits : (j - 1) * self.n_qubits]
            sigma_current = np.std(current_segment)
            sigma_previous = np.std(previous_segment)
            # Compute Pearson correlation between current and previous segments
            r_val = np.corrcoef(current_segment, previous_segment)[0, 1]
            if np.isnan(r_val):
                r_val = 0.0
            lambda_val = self.beta * (sigma_current / (sigma_current + sigma_previous + self.epsilon)) \
                         + (1 - self.beta) * ((r_val + 1) / 2)
            for i in range(self.n_qubits):
                combined = ((1 - lambda_val) * current_segment[i] + 
                            0.7 * lambda_val * previous_segment[i] + 
                            0.3 * lambda_val * pre_previous_segment[i])
                angle = self.rotation_multiplier * combined
                qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise CZ entanglement after each layer
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
