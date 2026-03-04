import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Unified Block Encoder with Calibrated Segmentation Feature Map

    This feature map implements a unified encoding block that combines global and local information from an 80-dimensional pre-normalized input.
    For each qubit i, two rotation angles are computed:
      - A global component: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i,j] x[j], computed using a fixed weight matrix W.
      - A local component: φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j], computed over an adaptive overlapping group Gᵢ that is determined offline via statistical analysis.

    The unified block applied on each qubit is defined as:
      R_z(α · φ^(g)_i + δ · φ^(l)_i) followed by R_y(β · φ^(g)_i + γ · φ^(l)_i),
    where α, β, γ, δ are fixed, non-trainable scaling constants.

    This unified block is repeated n_opt times to balance expressivity and circuit complexity.
    Finally, a ladder entanglement layer (sequential CNOTs) and a bipartite entanglement layer
    (coupling qubits from two predetermined subsets) are applied to reinforce both local and global correlations.

    The circuit thus realizes the mapping:
      |Φ(x)⟩ = ( [∏_{l=1}^{n_opt} ( ⨂_{i=1}^{n_qubits}[ R_y(β φ^(g)_i + γ φ^(l)_i) R_z(α φ^(g)_i + δ φ^(l)_i) ] )]
                U_ladder U_bipartite ) |0⟩^(⊗ n_qubits)
    
    Note: Although the design is general, it will be executed on a 10-qubit simulator.
    """
    
    def __init__(self,
                 n_qubits: int,
                 n_opt: int = 3,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 delta: float = 1.0,
                 weight_matrix: np.ndarray = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                ) -> None:
        """
        Initialize the Optimized Unified Block Encoder with Calibrated Segmentation feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_opt (int): Number of repetitions of the unified encoding block.
            alpha (float): Scaling factor for the global contribution in the R_z rotation.
            beta (float): Scaling factor for the global contribution in the R_y rotation.
            gamma (float): Scaling factor for the local contribution in the R_y rotation.
            delta (float): Scaling factor for the local contribution in the R_z rotation.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) to compute the global rotation angles.
                                       If None, a matrix of ones is used by default.
            adaptive_group_size (int): Size of the adaptive feature group for each qubit.
            adaptive_group_overlap (int): Overlap between consecutive adaptive groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_opt = n_opt
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.adaptive_group_size = adaptive_group_size
        self.adaptive_group_overlap = adaptive_group_overlap
        
        # Initialize the fixed weight matrix; default is a matrix of ones if not provided
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix
        
        # Pre-compute adaptive feature groups for each qubit using a sliding window approach (to mimic offline calibrated segmentation)
        self.adaptive_groups = []
        step = self.adaptive_group_size - self.adaptive_group_overlap
        for i in range(n_qubits):
            start = i * step
            end = start + self.adaptive_group_size
            if end > 80:
                end = 80
            group = list(range(start, end))
            self.adaptive_groups.append(group)
        
        # Define bipartite subsets (offline optimized based on inter-feature correlations)
        half = n_qubits // 2
        self.bipartite_subset1 = list(range(0, half))
        self.bipartite_subset2 = list(range(half, n_qubits))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Optimized Unified Block Encoder with Calibrated Segmentation feature map.

        For each repetition (n_opt), the following operations are performed on every qubit i:
          1. Compute global rotation angle: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i,j] * x[j]
          2. Compute local rotation angle: φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j], where Gᵢ is the adaptive feature group for qubit i.
          3. Apply a unified rotation block:
               a. R_z with angle (α * φ^(g)_i + δ * φ^(l)_i)
               b. R_y with angle (β * φ^(g)_i + γ * φ^(l)_i)
        After all repetitions, the circuit applies:
          4. A ladder entanglement layer using sequential CNOTs between adjacent qubits.
          5. A bipartite entanglement layer coupling qubits from two predetermined subsets.

        Args:
            x (np.ndarray): Input data array with shape (80,), normalized to [0, 1].
        """
        # Repeat the unified block n_opt times
        for rep in range(self.n_opt):
            for i in range(self.n_qubits):
                # Compute the global rotation angle for qubit i as an inner product
                phi_global = np.dot(self.weight_matrix[i], x)
                
                # Compute the local rotation angle for qubit i over its adaptive group
                group_indices = self.adaptive_groups[i]
                phi_local = np.sum([x[j] for j in group_indices])
                
                # Calculate the unified rotation angles
                angle_rz = self.alpha * phi_global + self.delta * phi_local
                angle_ry = self.beta * phi_global + self.gamma * phi_local
                
                # Apply the unified block: first R_z then R_y
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])
        
        # Ladder Entanglement Layer: Apply sequential CNOTs between adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        
        # Bipartite Entanglement Layer: Couple qubits from two predetermined subsets
        n_pairs = min(len(self.bipartite_subset1), len(self.bipartite_subset2))
        for i in range(n_pairs):
            control = self.bipartite_subset1[i]
            target = self.bipartite_subset2[i]
            qml.CNOT(wires=[control, target])
