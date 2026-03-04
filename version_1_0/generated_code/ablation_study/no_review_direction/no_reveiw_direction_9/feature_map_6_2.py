import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Segmented Mixed Encoder with Bipartite Entanglement feature map.

    This feature map implements a two-step rotation per segmentation block on each qubit.
    In each segment, a global rotation is performed using a fixed inner product over the entire 80-dimensional input,
    followed by a local rotation based on an adaptively determined feature group (offline computed via fixed clustering criteria).
    The sequence is repeated for a specified number of segments. After encoding, a ladder entanglement layer
    (sequential CNOTs) and a bipartite entanglement layer (connecting two fixed qubit subsets) are applied.

    The overall operation on each qubit is:
        [∏ₘ=₁ⁿ_segments (R_z(α_g * Σ₍j=1₎⁸⁰ W[i,j] x_j)  R_y(β_l * Σ₍j∈Gᵢ₎ x_j))]
    where Gᵢ is the adaptive feature group for qubit i determined offline.
    """
    
    def __init__(self,
                 n_qubits: int,
                 n_segments: int = 3,
                 alpha_g: float = 1.0,
                 beta_l: float = 1.0,
                 weight_matrix: np.ndarray = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                ) -> None:
        """
        Initialize the Segmented Mixed Encoder with Bipartite Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_segments (int): Number of segmentation blocks to repeat the encoding.
            alpha_g (float): Scaling factor for the global R_z rotation.
            beta_l (float): Scaling factor for the local R_y rotation.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing the global inner product.
                                        If None, a matrix of ones is used.
            adaptive_group_size (int): Number of features in the candidate adaptive group for each qubit.
            adaptive_group_overlap (int): Overlap between adaptive groups of consecutive qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_segments = n_segments
        self.alpha_g = alpha_g
        self.beta_l = beta_l
        self.adaptive_group_size = adaptive_group_size
        self.adaptive_group_overlap = adaptive_group_overlap
        
        # Initialize fixed weight matrix; default to ones if not provided
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix
        
        # Pre-compute the adaptive feature groups for each qubit using a fixed offline scheme
        # For simplicity, we use a sliding window approach with overlap to mimic offline hierarchical clustering
        self.adaptive_groups = []
        step = self.adaptive_group_size - self.adaptive_group_overlap
        for i in range(n_qubits):
            start = i * step
            end = start + self.adaptive_group_size
            if end > 80:
                end = 80
            # The group is fixed (offline determined), so we simply store the indices
            group = list(range(start, end))
            self.adaptive_groups.append(group)
        
        # Define bipartite subsets (offline determined based on inter-feature correlations)
        # Here, we partition the qubits into two subsets
        half = n_qubits // 2
        self.bipartite_subset1 = list(range(0, half))
        self.bipartite_subset2 = list(range(half, n_qubits))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Segmented Mixed Encoder with Bipartite Entanglement feature map.

        The circuit performs the following steps:
          1. For each segmentation block (n_segments):
             a. For each qubit i, compute a global sum using the fixed weight vector: global_sum = Σ₍j=1₎⁸⁰ W[i,j] * x[j].
             b. Compute a local sum over the pre-determined adaptive feature group Gᵢ: local_sum = Σ₍j∈Gᵢ₎ x[j].
             c. Apply a global R_z rotation with angle (α_g * global_sum) and a local R_y rotation with angle (β_l * local_sum).
          2. Apply a ladder entanglement layer using sequential CNOT gates between adjacent qubits.
          3. Apply a bipartite entanglement layer by coupling corresponding qubits from two fixed subsets.

        Args:
            x (np.ndarray): Input data array with shape (80,), normalized to [0, 1].
        """
        # Repeat the alternating global-local rotation for each segmentation block
        for seg in range(self.n_segments):
            for i in range(self.n_qubits):
                # Compute the global sum: inner product of weight vector for qubit i and x
                global_sum = np.dot(self.weight_matrix[i], x)
                
                # Compute the local sum over the adaptive feature group for qubit i
                group_indices = self.adaptive_groups[i]
                local_sum = np.sum([x[j] for j in group_indices])
                
                # Apply global rotation: R_z with scaling factor alpha_g
                qml.RZ(phi=self.alpha_g * global_sum, wires=[i])
                
                # Apply local rotation: R_y with scaling factor beta_l
                qml.RY(phi=self.beta_l * local_sum, wires=[i])
        
        # Ladder Entanglement Layer: Sequentially entangle adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        
        # Bipartite Entanglement Layer: Couple qubits from two fixed subsets
        # Paired coupling between corresponding qubits in the two subsets
        n_pairs = min(len(self.bipartite_subset1), len(self.bipartite_subset2))
        for i in range(n_pairs):
            control = self.bipartite_subset1[i]
            target = self.bipartite_subset2[i]
            qml.CNOT(wires=[control, target])
