import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridMultiLayerOverlapFeatureMap(BaseFeatureMap):
    """
    Hybrid Multi-Layer Overlap Feature Map.

    This feature map begins by applying Hadamard gates on all qubits to prepare an unbiased superposition.
    The 80-dimensional PCA-reduced input is partitioned into 8 segments (layers) of 10 features each.
    
    For layer 1 (j = 1), the features are directly encoded using R_y rotations scaled by 2π.
    
    For layer 2, each qubit’s rotation angle is computed as a weighted sum of the current segment and the
    immediately preceding segment. Specifically, the rotation angle is
        2π * [ (1/(1 + H1')) * x_current + (H1'/(1 + H1')) * x_previous ],
    where
        H1' = β · (σ₂/(σ₂ + σ₁ + ε)) + (1 - β) · ((r_{2,1} + 1)/2),
    with σ₁ and σ₂ being the standard deviations of the first and second segments, r_{2,1} the Pearson
    correlation between them, β a fixed blending parameter, and ε a small constant to prevent division by zero.
    
    For layers j ≥ 3, each qubit’s rotation angle is computed as
        2π * [w₀^(j) · x^(j) + w₁^(j) · x^(j-1) + w₂^(j) · x^(j-2)],
    where the hybrid weights are determined by first computing
        H₁^(j) = β · (σ_j/(σ_j + σ_{j-1} + ε)) + (1 - β) · ((r_{j,j-1} + 1)/2),
        H₂^(j) = β · (σ_j/(σ_j + σ_{j-2} + ε)) + (1 - β) · ((r_{j,j-2} + 1)/2),
    then normalizing via
        S_j = 1 + H₁^(j) + 0.5 · H₂^(j),
        w₀^(j) = 1/S_j,  w₁^(j) = H₁^(j)/S_j,  w₂^(j) = (0.5 · H₂^(j))/S_j.
    
    After the rotations in each layer, full pairwise CZ entanglement is applied to capture global correlations.
    
    Default parameters assume a 10-qubit simulator and an 80-dimensional input (8 layers × 10 features).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = 2 * np.pi, 
                 beta: float = 0.5, epsilon: float = 1e-8) -> None:
        """
        Initialize the Hybrid Multi-Layer Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (segments). Defaults to 8.
            rotation_multiplier (float, optional): Scaling factor for rotation angles. Defaults to 2π.
            beta (float, optional): Blending parameter for hybrid weight calculation. Defaults to 0.5.
            epsilon (float, optional): Small constant to prevent division by zero. Defaults to 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.beta: float = beta
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Multi-Layer Overlap Feature Map.

        The input vector x is expected to have length n_qubits * layers (e.g., 80 for 10 qubits and 8 layers).
        The encoding procedure is as follows:
          1. Apply Hadamard gates to all qubits to create an unbiased superposition.
          2. For layer 1 (features 0 to 9):
             - Apply R_y rotations with angle = rotation_multiplier * x[i].
             - Apply full pairwise CZ entanglement.
          3. For layer 2 (features 10 to 19):
             - Compute the weight H1' from the standard deviations and Pearson correlation between
               the current (layer 2) and previous (layer 1) segments:
                     H1' = beta * (σ₂ / (σ₂ + σ₁ + ε)) + (1 - beta) * ((r + 1) / 2),
               where r is the Pearson correlation coefficient between segments 2 and 1.
             - Normalize with S = 1 + H1' and set weights:
                     w_current = 1/S,   w_previous = H1'/S.
             - For each qubit, apply R_y with angle = rotation_multiplier * [w_current * x_current + w_previous * x_previous].
             - Apply full pairwise CZ entanglement.
          4. For layers j ≥ 3 (features for current, previous, and pre-previous segments):
             - Let current_segment = x[10*j : 10*j + 10],
               previous_segment = x[10*(j-1) : 10*(j-1) + 10], and
               pre_previous_segment = x[10*(j-2) : 10*(j-2) + 10].
             - Compute standard deviations σ_j, σ_{j-1}, and σ_{j-2}, and Pearson correlations r1 and r2
               between current & previous, and current & pre-previous segments, respectively.
             - Calculate hybrid weights:
                     H1 = beta * (σ_j / (σ_j + σ_{j-1} + ε)) + (1 - beta) * ((r1 + 1) / 2),
                     H2 = beta * (σ_j / (σ_j + σ_{j-2} + ε)) + (1 - beta) * ((r2 + 1) / 2).
             - Normalize with S_j = 1 + H1 + 0.5 * H2 and set:
                     w0 = 1/S_j,   w1 = H1/S_j,   w2 = (0.5 * H2)/S_j.
             - For each qubit, apply R_y with angle = rotation_multiplier * [w0 * x_current + w1 * x_previous + w2 * x_pre_previous].
             - Apply full pairwise CZ entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ).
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
        
        # Apply full pairwise CZ entanglement after Layer 1
        for q in range(self.n_qubits - 1):
            for r in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, r])
        
        # Layers 2 to 8
        for j in range(1, self.layers):
            # For layer j+1; j==1 corresponds to Layer 2, j>=2 corresponds to Layers 3...8
            if j == 1:
                # Layer 2: immediate overlap
                current_segment = x[j * self.n_qubits:(j + 1) * self.n_qubits]
                previous_segment = x[0:self.n_qubits]
                sigma_current = np.std(current_segment)
                sigma_previous = np.std(previous_segment)
                r_val = np.corrcoef(current_segment, previous_segment)[0, 1]
                if np.isnan(r_val):
                    r_val = 0.0
                H1_prime = self.beta * (sigma_current / (sigma_current + sigma_previous + self.epsilon)) \
                           + (1 - self.beta) * ((r_val + 1) / 2)
                S_val = 1 + H1_prime
                w_current = 1 / S_val
                w_previous = H1_prime / S_val
                for i in range(self.n_qubits):
                    combined = w_current * current_segment[i] + w_previous * previous_segment[i]
                    angle = self.rotation_multiplier * combined
                    qml.RY(phi=angle, wires=[i])
            else:
                # Layers 3 to 8: hybrid immediate and second-overlap
                current_segment = x[j * self.n_qubits:(j + 1) * self.n_qubits]
                previous_segment = x[(j - 1) * self.n_qubits:j * self.n_qubits]
                pre_previous_segment = x[(j - 2) * self.n_qubits:(j - 1) * self.n_qubits]
                sigma_current = np.std(current_segment)
                sigma_prev = np.std(previous_segment)
                sigma_preprev = np.std(pre_previous_segment)
                r1 = np.corrcoef(current_segment, previous_segment)[0, 1]
                r2 = np.corrcoef(current_segment, pre_previous_segment)[0, 1]
                if np.isnan(r1):
                    r1 = 0.0
                if np.isnan(r2):
                    r2 = 0.0
                H1 = self.beta * (sigma_current / (sigma_current + sigma_prev + self.epsilon)) \
                     + (1 - self.beta) * ((r1 + 1) / 2)
                H2 = self.beta * (sigma_current / (sigma_current + sigma_preprev + self.epsilon)) \
                     + (1 - self.beta) * ((r2 + 1) / 2)
                S_j = 1 + H1 + 0.5 * H2
                w0 = 1 / S_j
                w1 = H1 / S_j
                w2 = (0.5 * H2) / S_j
                for i in range(self.n_qubits):
                    combined = (w0 * current_segment[i] + 
                                w1 * previous_segment[i] + 
                                w2 * pre_previous_segment[i])
                    angle = self.rotation_multiplier * combined
                    qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise CZ entanglement after each layer
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
