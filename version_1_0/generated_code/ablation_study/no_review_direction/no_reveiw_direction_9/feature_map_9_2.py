import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed
from typing import Optional, List


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Interleaved Encoder with Dynamic Global Bridging Feature Map

    This feature map encodes an 80-dimensional pre-normalized input into a quantum circuit on n_qubits (e.g., 10 qubits).
    For each qubit i, two encoding components are computed:
      - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i,j] * x[j]
      - Local encoding:  φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j], where Gᵢ is an adaptive overlapping group determined offline
        based on extended statistical metrics.

    The encoding is divided into n_opt segmentation blocks. In each block, an alternating rotation schedule is used:
      - For odd-numbered segments (1-indexed): Apply R_z(α * φ^(g)_i) first, then R_y(β * φ^(l)_i).
      - For even-numbered segments: Apply R_y(β * φ^(l)_i) first, then R_z(α * φ^(g)_i).

    Between segmentation blocks, two entanglement layers are applied:
      1. Ladder entanglement layer: Applies CNOT gates between adjacent qubits.
      2. Dynamic global bridging layer: Computes a combined encoding cᵢ = φ^(g)_i + φ^(l)_i for each qubit, sorts the qubits by cᵢ,
         and pairs adjacent qubits (in the sorted order) using CNOT, thereby connecting qubits with similar encoding profiles.

    The overall circuit prepares the state |Φ(x)⟩ = (∏ (U_bridge^(dynamic) U_ladder ⨂ [rotations])) |0⟩^(⊗n_qubits).
    """

    def __init__(self,
                 n_qubits: int,
                 n_opt: int = 2,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 weight_matrix: Optional[np.ndarray] = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                 ) -> None:
        """
        Initialize the Hybrid Interleaved Encoder with Dynamic Global Bridging feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_opt (int): Number of segmentation blocks to repeat the encoding sequence.
            alpha (float): Scaling constant for the global encoding in R_z rotations.
            beta (float): Scaling constant for the local encoding in R_y rotations.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing global encoding.
                                       If None, a default matrix of ones is used.
            adaptive_group_size (int): Size of the adaptive overlapping group for local encoding.
            adaptive_group_overlap (int): Overlap size between consecutive groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_opt: int = n_opt
        self.alpha: float = alpha
        self.beta: float = beta
        
        # Initialize the fixed weight matrix; if None, use a default matrix of ones
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix
        
        # Define adaptive overlapping groups for local encoding using a sliding window approach
        self.adaptive_groups: List[List[int]] = []
        step = max(1, adaptive_group_size - adaptive_group_overlap)
        for i in range(n_qubits):
            start = i * step
            end = min(start + adaptive_group_size, 80)
            self.adaptive_groups.append(list(range(start, end)))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Interleaved Encoder with Dynamic Global Bridging feature map.

        For each segmentation block m (from 1 to n_opt):
          1. For each qubit i, compute:
             - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i,j] * x[j]
             - Local encoding: φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j]
          2. Apply rotations in an interleaved manner:
             - If the segmentation block is odd (1-indexed):
                   R_z(α * φ^(g)_i) followed by R_y(β * φ^(l)_i)
             - If the segmentation block is even:
                   R_y(β * φ^(l)_i) followed by R_z(α * φ^(g)_i)
          3. Apply a ladder entanglement layer: connect adjacent qubits with CNOT gates.
          4. Compute the combined encoding cᵢ = φ^(g)_i + φ^(l)_i for each qubit, sort the qubits by cᵢ, 
             and apply a dynamic bridging layer by pairing adjacent qubits in the sorted order with a CNOT gate.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        for m in range(self.n_opt):
            combined_list = []  # Container for combined encodings for dynamic bridging
            for i in range(self.n_qubits):
                # Compute global encoding: φ^(g)_i
                phi_global = np.dot(self.weight_matrix[i], x)
                
                # Compute local encoding: φ^(l)_i
                group_indices = self.adaptive_groups[i]
                phi_local = sum(x[j] for j in group_indices)
                
                # Apply rotations based on block parity (using 0-indexing: even m -> 1-indexed odd block)
                if m % 2 == 0:
                    # For odd segmentation blocks: R_z(α * φ^(g)_i) then R_y(β * φ^(l)_i)
                    qml.RZ(phi=self.alpha * phi_global, wires=[i])
                    qml.RY(phi=self.beta * phi_local, wires=[i])
                else:
                    # For even segmentation blocks: R_y(β * φ^(l)_i) then R_z(α * φ^(g)_i)
                    qml.RY(phi=self.beta * phi_local, wires=[i])
                    qml.RZ(phi=self.alpha * phi_global, wires=[i])

                # Store the combined encoding for dynamic bridging
                combined_list.append(phi_global + phi_local)
            
            # Ladder entanglement layer: Apply CNOT between adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Dynamic global bridging layer:
            # Sort qubits based on their combined encoding values and entangle adjacent pairs
            combined_array = np.array(combined_list)
            sorted_indices = np.argsort(combined_array)
            for k in range(0, self.n_qubits - 1, 2):
                control = int(sorted_indices[k])
                target = int(sorted_indices[k + 1])
                qml.CNOT(wires=[control, target])
