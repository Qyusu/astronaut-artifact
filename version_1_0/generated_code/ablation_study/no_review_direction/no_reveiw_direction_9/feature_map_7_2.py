import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Alternating Ordered Encoder with Optimized Segmentation and Global Bridging Feature Map

    This feature map partitions the encoding into n blocks (n_blocks) determined via offline calibration.
    For each qubit i, two rotation angles are computed:
      - Global rotation angle: φ^(g)_i = Σ_{j=1}^{80} W[i,j] * x[j], using a fixed weight matrix W.
      - Local rotation angle: φ^(l)_i = Σ_{j ∈ G_i} x[j], where G_i is an adaptive overlapping group
        determined via offline statistical analysis (e.g. using metrics like MAD, correlation, variance,
        mutual information, skewness, and kurtosis).

    In odd-numbered segments, the rotations are applied in the order:
         R_z(α·φ^(g)_i) followed by R_y(β·φ^(l)_i)
    while in even-numbered segments the order is inverted:
         R_y(β·φ^(l)_i) followed by R_z(α·φ^(g)_i).

    After applying the n_blocks of encoded rotations on each qubit, the circuit applies two entangling layers:
      1. A ladder (sequential) entanglement layer coupling adjacent qubits via CNOTs.
      2. A global bridging entanglement layer which interlinks predetermined qubit subsets 
         (e.g. first half and second half) via CNOTs.

    The overall quantum circuit thus implements the mapping:
      |Φ(x)⟩ = U_bridge U_ladder ∏_{m=1}^{n_blocks}  ⨂_{i=1}^{n_qubits} {
                    R_z(α·φ^(g)_i) R_y(β·φ^(l)_i)  (if m is odd), or
                    R_y(β·φ^(l)_i) R_z(α·φ^(g)_i)  (if m is even)
               } |0⟩^(⊗ n_qubits)
    
    Note: Although this design is generally applicable, it will be executed on a 10-qubit simulator.
    """

    def __init__(self,
                 n_qubits: int,
                 n_blocks: int = 2,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 weight_matrix: np.ndarray = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                 ) -> None:
        """
        Initialize the Alternating Ordered Encoder with Optimized Segmentation and Global Bridging feature map.

        Args:
            n_qubits (int): Number of qubits (e.g. 10).
            n_blocks (int): Number of alternating encoding blocks (segments).
            alpha (float): Scaling factor for the global rotation in the R_z gate.
            beta (float): Scaling factor for the local rotation in the R_y gate.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) to compute φ^(g)_i.
                                        If None, a default matrix of ones is used.
            adaptive_group_size (int): Size of the adaptive feature group for each qubit.
            adaptive_group_overlap (int): Overlap between consecutive adaptive groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.alpha = alpha
        self.beta = beta
        self.adaptive_group_size = adaptive_group_size
        self.adaptive_group_overlap = adaptive_group_overlap
        
        # Initialize the fixed weight matrix; if not provided, use a default matrix of ones
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix
        
        # Pre-compute adaptive feature groups for each qubit using a sliding window approach
        self.adaptive_groups = []
        step = max(1, self.adaptive_group_size - self.adaptive_group_overlap)  # Ensure positive step
        for i in range(n_qubits):
            start = i * step
            end = start + self.adaptive_group_size
            if end > 80:
                end = 80
            group = list(range(start, end))
            self.adaptive_groups.append(group)
        
        # Define bridging subsets for the global bridging entanglement layer
        half = n_qubits // 2
        self.bridge_subset1 = list(range(0, half))
        self.bridge_subset2 = list(range(half, n_qubits))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Alternating Ordered Encoder with Optimized Segmentation and Global Bridging feature map.

        For each encoding block m (from 1 to n_blocks), the following steps are performed on every qubit i:
          1. Compute the global rotation angle: φ^(g)_i = Σ_{j=1}^{80} W[i,j] * x[j].
          2. Compute the local rotation angle: φ^(l)_i = Σ_{j ∈ G_i} x[j], where G_i is the adaptive group for qubit i.
          3. Apply, depending on the block parity:
             - If m is odd: R_z(α·φ^(g)_i) followed by R_y(β·φ^(l)_i).
             - If m is even: R_y(β·φ^(l)_i) followed by R_z(α·φ^(g)_i).
        After all blocks, the circuit applies:
          4. A ladder entanglement layer (sequential adjacent CNOTs).
          5. A global bridging entanglement layer (CNOTs coupling qubits from predetermined subsets).

        Args:
            x (np.ndarray): Input data array of shape (80,), normalized to [0, 1].
        """
        # Apply alternating encoding blocks
        for m in range(1, self.n_blocks + 1):  # Using 1-indexed block count for clarity
            for i in range(self.n_qubits):
                # Compute global rotation angle for qubit i
                phi_global = np.dot(self.weight_matrix[i], x)
                
                # Compute local rotation angle for qubit i over its adaptive group
                group_indices = self.adaptive_groups[i]
                phi_local = np.sum([x[j] for j in group_indices])
                
                # Apply rotations in order depending on block parity
                if m % 2 == 1:  # Odd block: global then local
                    qml.RZ(phi=self.alpha * phi_global, wires=[i])
                    qml.RY(phi=self.beta * phi_local, wires=[i])
                else:  # Even block: local then global
                    qml.RY(phi=self.beta * phi_local, wires=[i])
                    qml.RZ(phi=self.alpha * phi_global, wires=[i])
        
        # Ladder Entanglement Layer: Apply sequential CNOTs between adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        
        # Global Bridging Entanglement Layer: Couple qubits from the two predetermined bridging subsets
        n_pairs = min(len(self.bridge_subset1), len(self.bridge_subset2))
        for j in range(n_pairs):
            control = self.bridge_subset1[j]
            target = self.bridge_subset2[j]
            qml.CNOT(wires=[control, target])
