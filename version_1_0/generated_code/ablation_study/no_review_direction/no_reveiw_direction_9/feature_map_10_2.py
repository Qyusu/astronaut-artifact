import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Dual-Blended Encoder with Enhanced Bridging Feature Map

    This feature map encodes an 80-dimensional pre-normalized input into a quantum circuit on n_qubits (e.g., 10 qubits).
    For each qubit i, two features are computed:
      - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i, j] * x[j], using a fixed weight matrix W.
      - Local encoding:  φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j], where the adaptive group Gᵢ is determined offline using robust statistical metrics.

    The circuit is divided into n_opt segmentation blocks. In each block, the following operations occur:
      - In odd-numbered blocks (m = 1, 3, ...):
            Each qubit i undergoes an R_z rotation with angle α · (φ^(g)_i + λ · φ^(l)_i) followed by an R_y rotation with angle β · (φ^(g)_i + μ · φ^(l)_i).
      - In even-numbered blocks (m = 2, 4, ...):
            The rotation order is reversed: first R_y with angle β · (φ^(g)_i + μ · φ^(l)_i) then R_z with angle α · (φ^(g)_i + λ · φ^(l)_i).

    After the rotational encodings in each segmentation block, two entanglement layers are applied:
      1. A ladder layer that couples adjacent qubits using CNOT gates.
      2. A dynamic global bridging layer that pairs qubits with similar combined global-local profiles (computed as φ^(g)_i + φ^(l)_i) using CNOT gates.

    The weighting factors α, β, λ (denoted as lam here), and μ, as well as the segmentation depth, are determined offline and remain fixed.
    """

    def __init__(self,
                 n_qubits: int,
                 n_opt: int = 2,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 lam: float = 1.0,
                 mu: float = 1.0,
                 weight_matrix: Optional[np.ndarray] = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                 ) -> None:
        """
        Initialize the Hybrid Dual-Blended Encoder with Enhanced Bridging feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_opt (int): Number of segmentation blocks for the encoding sequence.
            alpha (float): Scaling factor for the R_z rotation (global + lam * local) in odd blocks.
            beta (float): Scaling factor for the R_y rotation (global + mu * local) in odd blocks.
            lam (float): Weight for the local feature in the R_z rotation angle.
            mu (float): Weight for the local feature in the R_y rotation angle.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing global encoding.
                                        If None, a default matrix of ones is used.
            adaptive_group_size (int): Size of the adaptive group for local encoding.
            adaptive_group_overlap (int): Overlap between consecutive adaptive groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_opt: int = n_opt
        self.alpha: float = alpha
        self.beta: float = beta
        self.lam: float = lam
        self.mu: float = mu

        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix

        # Define adaptive groups for local encoding using a sliding window approach
        self.adaptive_groups: List[List[int]] = []
        step = max(1, adaptive_group_size - adaptive_group_overlap)
        for i in range(n_qubits):
            start = i * step
            end = min(start + adaptive_group_size, 80)
            self.adaptive_groups.append(list(range(start, end)))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Dual-Blended Encoder with Enhanced Bridging feature map.

        For each segmentation block m (1 to n_opt):
          1. For each qubit i, compute:
             - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i, j] * x[j]
             - Local encoding: φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j]
          2. In odd-numbered blocks, apply the rotations in the order:
             R_z(α*(φ^(g)_i + lam*φ^(l)_i)) then R_y(β*(φ^(g)_i + mu*φ^(l)_i)).
             In even-numbered blocks, apply them in reverse order.
          3. Apply a ladder entanglement layer coupling adjacent qubits via CNOT gates.
          4. Apply a dynamic global bridging layer by connecting qubits with similar combined profiles (φ^(g)_i + φ^(l)_i) using CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values normalized to [0, 1].
        """
        for m in range(self.n_opt):
            combined_encodings = []  # to store combined global-local profiles for bridging
            for i in range(self.n_qubits):
                # Compute global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i, j] * x[j]
                phi_global = np.dot(self.weight_matrix[i], x)

                # Compute local encoding: φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j]
                group_indices = self.adaptive_groups[i]
                phi_local = sum(x[j] for j in group_indices)

                # Combined profile used for dynamic bridging
                combined = phi_global + phi_local
                combined_encodings.append(combined)

                # Apply rotations based on the block being odd or even (using m+1 for block index)
                if ((m + 1) % 2) == 1:  # Odd-numbered block: R_z then R_y
                    qml.RZ(phi=self.alpha * (phi_global + self.lam * phi_local), wires=[i])
                    qml.RY(phi=self.beta * (phi_global + self.mu * phi_local), wires=[i])
                else:  # Even-numbered block: R_y then R_z
                    qml.RY(phi=self.beta * (phi_global + self.mu * phi_local), wires=[i])
                    qml.RZ(phi=self.alpha * (phi_global + self.lam * phi_local), wires=[i])

            # Ladder entanglement layer: couple adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # Dynamic global bridging layer: sort qubits by combined profile and pair adjacent ones
            sorted_indices = np.argsort(np.array(combined_encodings))
            for j in range(0, len(sorted_indices) - 1, 2):
                control = int(sorted_indices[j])
                target = int(sorted_indices[j + 1])
                qml.CNOT(wires=[control, target])
