import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Interleaved Cascade Encoder with MAD Tuning feature map.

    This feature map constructs a cascaded rotation sequence per qubit that interleaves local rotations,
    computed on adaptive feature groups filtered by a Median Absolute Deviation (MAD)-based threshold, with
    global rotations derived from a fixed weight inner product over the entire 80-dimensional input.

    The per-qubit encoding is given by:
      R_y(β₁ * Σ₍ⱼ∈G_MAD₍ᵢ₎₎ x[j]) → R_z(α₁ * Σ₍ⱼ₌₁₎⁸⁰ W[i,j] * x[j]) →
      R_y(β₂ * Σ₍ⱼ∈G_MAD₍ᵢ₎₎ x[j]) → R_z(α₂ * Σ₍ⱼ₌₁₎⁸⁰ W[i,j] * x[j])
    where G_MAD₍ᵢ₎ is an overlapping candidate feature group for qubit i selected via a sliding window and refined using MAD filtering.

    After local and global rotations, a two-tier entanglement strategy is applied:
      1. Ladder Entanglement: Sequentially couples adjacent qubits via CNOT gates.
      2. Direct Coupling: Entangles pairs of qubits whose adaptive groups share at least a fixed number of common features.

    All operations are non-trainable and based on fixed, linear functions. This design is independent of the number of qubits,
    though it will be executed on a 10-qubit simulator.
    """
    
    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 1,
                 alpha1: float = 1.0,
                 alpha2: float = 1.0,
                 beta1: float = 1.0,
                 beta2: float = 1.0,
                 weight_matrix: np.ndarray = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2,
                 mad_threshold_factor: float = 0.5,
                 similarity_threshold: int = 2
                ) -> None:
        """
        Initialize the Interleaved Cascade Encoder with MAD Tuning feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_layers (int): Number of layers in the feature map circuit.
            alpha1 (float): Scaling factor for the first global R_z rotation.
            alpha2 (float): Scaling factor for the second global R_z rotation.
            beta1 (float): Scaling factor for the first local R_y rotation.
            beta2 (float): Scaling factor for the second local R_y rotation.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for global rotations.
                                        If None, defaults to a matrix of ones.
            adaptive_group_size (int): Number of features in the candidate adaptive group for each qubit.
            adaptive_group_overlap (int): Overlap between consecutive adaptive groups.
            mad_threshold_factor (float): Factor to determine the threshold for filtering based on MAD.
            similarity_threshold (int): Minimum number of overlapping features required for direct coupling.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.beta1 = beta1
        self.beta2 = beta2
        self.adaptive_group_size = adaptive_group_size
        self.adaptive_group_overlap = adaptive_group_overlap
        self.mad_threshold_factor = mad_threshold_factor
        self.similarity_threshold = similarity_threshold
        
        # Initialize fixed weight matrix; if not provided, default to ones
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix
            
    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Interleaved Cascade Encoder with MAD Tuning.

        For each layer, the following steps are performed:
          1. For each qubit, determine an adaptive candidate group via a sliding window over the 80 input features.
             The candidate group is then refined by retaining only those features whose values exceed
             (median + mad_threshold_factor * MAD) of the group. If no features pass the threshold,
             the original candidate group is used.
          2. Compute the local sum as the sum over the selected group and the global sum as the weighted 
             inner product with the fixed weight vector for that qubit.
          3. Apply a cascaded rotation sequence on each qubit:
                 R_y(beta1 * local_sum) → R_z(alpha1 * global_sum) → R_y(beta2 * local_sum) → R_z(alpha2 * global_sum)
          4. Apply a ladder entanglement layer using sequential CNOT gates.
          5. Apply a direct coupling layer where qubit pairs with sufficient adaptive overlap are entangled using CNOT.

        Args:
            x (np.ndarray): Input data array with shape (80,), normalized to [0, 1].
        """
        for layer in range(self.n_layers):
            # List to store the refined (MAD-filtered) adaptive groups for each qubit
            adaptive_groups = []
            
            # Calculate the effective step size for the sliding window
            step = self.adaptive_group_size - self.adaptive_group_overlap
            
            # Local and global encoding for each qubit
            for i in range(self.n_qubits):
                # Determine candidate adaptive group indices using a sliding window
                start = i * step
                end = start + self.adaptive_group_size
                if end > 80:
                    end = 80
                candidate_group = list(range(start, end))
                
                # Refine candidate group using MAD-based thresholding
                group_values = x[candidate_group]
                median_val = np.median(group_values)
                mad_val = np.median(np.abs(group_values - median_val))
                threshold = median_val + self.mad_threshold_factor * mad_val
                filtered_group = [j for j in candidate_group if x[j] > threshold]
                
                # If filtering yields an empty set, use the candidate group
                if len(filtered_group) == 0:
                    filtered_group = candidate_group
                adaptive_groups.append(filtered_group)
                
                # Compute local sum from the adaptive group and global sum over all features
                local_sum = np.sum([x[j] for j in filtered_group])
                global_sum = np.dot(self.weight_matrix[i], x)
                
                # Cascaded rotation sequence for qubit i
                qml.RY(phi=self.beta1 * local_sum, wires=[i])
                qml.RZ(phi=self.alpha1 * global_sum, wires=[i])
                qml.RY(phi=self.beta2 * local_sum, wires=[i])
                qml.RZ(phi=self.alpha2 * global_sum, wires=[i])
            
            # Ladder Entanglement Layer: sequentially entangle adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Direct Coupling Layer: entangle qubits with significant adaptive overlap
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    overlap = len(set(adaptive_groups[i]).intersection(set(adaptive_groups[j])))
                    if overlap >= self.similarity_threshold:
                        qml.CNOT(wires=[i, j])
