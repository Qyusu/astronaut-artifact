import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Three-Stage Interleaved Encoder with Global Bridging Feature Map

    This feature map applies a three-stage encoding per qubit that incorporates both global and local contributions.

    For each qubit i:
      - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W₍ij₎ * xⱼ, computed using a fixed weight matrix.
      - Local encoding: φ^(l)_i = Σ₍j ∈ Gᵢ₎ xⱼ, where Gᵢ is an overlapping feature group determined offline.

    In every segmentation block (with n_opt blocks determined offline):
      1. Apply an R_z rotation with angle α · φ^(g)_i (to capture global trends).
      2. Apply an R_y rotation with angle β · (φ^(g)_i + φ^(l)_i) (to blend global and local contributions).
      3. Apply a concluding R_z rotation with angle δ · φ^(l)_i (to emphasize local details).

    After the per-qubit rotations, a ladder entanglement layer (via adjacent CNOTs) is applied, followed by a global bridging layer
    which couples qubits from two predefined subsets, effectively preserving permutation symmetry.

    The overall state is given by:
      |Φ(x)⟩ = (∏ₘ₌₁^(n_opt) U_bridge U_ladder ⨂₍ᵢ₌₁₎^(n_qubits) [R_z(α φ^(g)_i) R_y(β (φ^(g)_i+φ^(l)_i)) R_z(δ φ^(l)_i)]) |0⟩^(⊗ n_qubits)

    Although the design is independent of the number of qubits, this implementation is targeted for a 10-qubit simulator.
    """

    def __init__(self,
                 n_qubits: int,
                 n_opt: int = 2,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 delta: float = 1.0,
                 weight_matrix: np.ndarray = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                 ) -> None:
        """
        Initialize the Hybrid Three-Stage Interleaved Encoder with Global Bridging feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            n_opt (int): Number of segmentation blocks (determined offline).
            alpha (float): Scaling factor for the global encoding used in the first R_z rotation.
            beta (float): Scaling factor for the blended encoding in the R_y rotation.
            delta (float): Scaling factor for the local encoding used in the second R_z rotation.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing φ^(g)_i.
                                         If None, a default ones matrix is used.
            adaptive_group_size (int): Size of the overlapping feature group for local encoding.
            adaptive_group_overlap (int): Overlap between consecutive groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_opt = n_opt
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.adaptive_group_size = adaptive_group_size
        self.adaptive_group_overlap = adaptive_group_overlap

        # Initialize the fixed weight matrix; if None, use a default ones matrix
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix

        # Pre-compute adaptive (local) feature groups for each qubit using a sliding-window approach
        self.adaptive_groups = []
        step = max(1, self.adaptive_group_size - self.adaptive_group_overlap)  # ensure positive step size
        for i in range(n_qubits):
            start = i * step
            end = start + self.adaptive_group_size
            # Clip the group to not exceed the 80 available features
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
        Construct the quantum circuit for the Hybrid Three-Stage Interleaved Encoder with Global Bridging feature map.

        For each segmentation block (m from 1 to n_opt):
          1. For each qubit i, compute:
             - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i, j] * x[j]
             - Local encoding: φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j]
          2. Apply three rotations on qubit i:
             - R_z with angle (alpha * φ^(g)_i)
             - R_y with angle (beta * (φ^(g)_i + φ^(l)_i))
             - R_z with angle (delta * φ^(l)_i)
          3. Apply a ladder entanglement layer: CNOTs between adjacent qubits.
          4. Apply a global bridging entanglement layer: CNOTs connecting qubits from two predefined bridging subsets.

        Args:
            x (np.ndarray): Input data array of shape (80,), pre-normalized to [0, 1].
        """
        for m in range(self.n_opt):
            # Apply the three-stage rotations for each qubit
            for i in range(self.n_qubits):
                # Global encoding: weighted sum over all 80 features
                phi_global = np.dot(self.weight_matrix[i], x)

                # Local encoding: sum over features in the adaptive group for qubit i
                group_indices = self.adaptive_groups[i]
                phi_local = sum(x[j] for j in group_indices)

                # First rotation: R_z with angle proportional to the global encoding
                qml.RZ(phi=self.alpha * phi_global, wires=[i])
                
                # Second rotation: R_y with angle proportional to the sum of global and local encodings
                qml.RY(phi=self.beta * (phi_global + phi_local), wires=[i])
                
                # Third rotation: R_z with angle proportional to the local encoding
                qml.RZ(phi=self.delta * phi_local, wires=[i])
            
            # Ladder entanglement layer: sequential CNOTs connecting adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Global bridging entanglement layer: connect qubits from two predefined bridging subsets
            n_pairs = min(len(self.bridge_subset1), len(self.bridge_subset2))
            for j in range(n_pairs):
                control = self.bridge_subset1[j]
                target = self.bridge_subset2[j]
                qml.CNOT(wires=[control, target])
