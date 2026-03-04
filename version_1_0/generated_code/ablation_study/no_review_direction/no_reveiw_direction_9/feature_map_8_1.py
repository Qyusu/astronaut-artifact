import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Unified Blended Rotation Encoder with Optimized Segmentation Feature Map

    This feature map computes a blended rotation angle for each qubit based on a global encoding
    and a local encoding of an 80-dimensional input vector. For qubit i:
      - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i, j] * x[j], where W is a fixed weight matrix.
      - Local encoding: φ^(l)_i = Σ₍j ∈ G_i₎ x[j], where G_i is an overlapping feature group selected offline.
    The blended angle is then computed as: θ_i = α · φ^(g)_i + β · φ^(l)_i.

    In each segmentation block (n_opt in total), each qubit applies an R_y(θ_i) rotation followed by an R_z(θ_i) rotation.
    After the rotations, a ladder entanglement layer (adjacent CNOTs) and a global bridging entanglement layer (connecting
    predetermined qubit subsets) are applied to propagate local and global correlations, respectively.

    The overall circuit is given by:
      |Φ(x)⟩ = (∏ₗ₌₁^(n_opt) U_bridge U_ladder (⊗₍i=1₎^(n_qubits) [R_z(θ_i) R_y(θ_i)])) |0⟩^(⊗ n_qubits)
    with n_qubits typically set to 10 for the simulator, though the method does not strictly depend on it.
    """

    def __init__(self,
                 n_qubits: int,
                 n_opt: int = 2,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 weight_matrix: np.ndarray = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                 ) -> None:
        """
        Initialize the Unified Blended Rotation Encoder with Optimized Segmentation feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            n_opt (int): Number of segmentation blocks (determined offline).
            alpha (float): Scaling factor for the global encoding contribution.
            beta (float): Scaling factor for the local encoding contribution.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing φ^(g)_i.
                                        If None, a default matrix of ones is used.
            adaptive_group_size (int): Size of the overlapping feature group for local encoding.
            adaptive_group_overlap (int): Overlap between consecutive groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_opt = n_opt
        self.alpha = alpha
        self.beta = beta
        self.adaptive_group_size = adaptive_group_size
        self.adaptive_group_overlap = adaptive_group_overlap
        
        # Initialize the fixed weight matrix; if None, use a default ones matrix
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix
        
        # Pre-compute adaptive (local) feature groups for each qubit using a sliding window approach
        self.adaptive_groups = []
        step = max(1, self.adaptive_group_size - self.adaptive_group_overlap)  # ensure positive step size
        for i in range(n_qubits):
            start = i * step
            end = start + self.adaptive_group_size
            if end > 80:
                end = 80
            group = list(range(start, end))
            self.adaptive_groups.append(group)
        
        # Define bridging subsets for the global bridging entanglement layer (e.g., first half vs second half)
        half = n_qubits // 2
        self.bridge_subset1 = list(range(0, half))
        self.bridge_subset2 = list(range(half, n_qubits))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Unified Blended Rotation Encoder with Optimized Segmentation feature map.

        For each segmentation block (l from 1 to n_opt):
          1. For each qubit i, compute:
             - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i,j] · x[j]
             - Local encoding: φ^(l)_i = Σ₍j ∈ G_i₎ x[j]
             - Blended angle: θ_i = α · φ^(g)_i + β · φ^(l)_i
          2. Apply rotations on qubit i: R_y(θ_i) followed by R_z(θ_i).
          3. Apply a ladder entanglement layer (CNOTs between adjacent qubits).
          4. Apply a global bridging entanglement layer (CNOTs between predetermined bridging subsets).

        Args:
            x (np.ndarray): Input data array of shape (80,), pre-normalized to [0, 1].
        """
        for l in range(self.n_opt):
            # Apply rotation encoding for each qubit in the current segmentation block
            for i in range(self.n_qubits):
                # Global encoding: weighted sum over all 80 features
                phi_global = np.dot(self.weight_matrix[i], x)
                
                # Local encoding: sum over features in the adaptive group for qubit i
                group_indices = self.adaptive_groups[i]
                phi_local = sum(x[j] for j in group_indices)
                
                # Blended rotation angle: combination of global and local encoding
                theta = self.alpha * phi_global + self.beta * phi_local
                
                # Apply R_y followed by R_z rotations using the blended angle
                qml.RY(phi=theta, wires=[i])
                qml.RZ(phi=theta, wires=[i])
            
            # Ladder entanglement layer: sequential CNOTs connecting adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Global bridging entanglement layer: couple qubits from the two predetermined bridging subsets
            n_pairs = min(len(self.bridge_subset1), len(self.bridge_subset2))
            for j in range(n_pairs):
                control = self.bridge_subset1[j]
                target = self.bridge_subset2[j]
                qml.CNOT(wires=[control, target])
