import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed
from typing import Optional, List


class SeedFeatureMap(BaseFeatureMap):
    """
    Cascade Adaptive Blending Encoder with Optimized Calibration Feature Map

    This feature map encodes an 80-dimensional pre-normalized input into a quantum circuit on n_qubits (e.g., 10 qubits).
    For each qubit i, two encoding components are computed:
        - Global encoding: φ^(g)_i = Σ_{j=1}^{80} W[i,j] * x[j], using a fixed weight matrix W.
        - Local encoding:  φ^(l)_i = Σ_{j ∈ G_i} x[j], where G_i is an adaptive overlapping group determined offline using robust statistical metrics.

    Each segmentation block (total n_opt blocks) applies a three-stage rotation:
        1. R_y(γ * φ^(g)_i) to capture the global trend.
        2. R_z(δ * φ^(l)_i) to encode local features.
        3. R_y(κ * (φ^(g)_i + φ^(l)_i)) to blend both contributions.

    Following the rotations in each block, two entanglement layers are applied:
        - A ladder layer that links adjacent qubits using CNOT gates.
        - A profile-optimized bridging layer that connects qubits with similar local statistical profiles (determined by sorting the local encodings) using CNOT gates.

    The overall circuit is constructed as
        |Φ(x)⟩ = (∏_{l=1}^{n_opt} U_bridge^(enh) U_ladder ⨂ [rotations]) |0⟩^(⊗n_qubits),
    with the parameters γ, δ, κ, and segmentation depth n_opt fixed via offline calibration.
    """

    def __init__(self,
                 n_qubits: int,
                 n_opt: int = 2,
                 gamma: float = 1.0,
                 delta: float = 1.0,
                 kappa: float = 1.0,
                 weight_matrix: Optional[np.ndarray] = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2
                 ) -> None:
        """
        Initialize the Cascade Adaptive Blending Encoder with Optimized Calibration feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_opt (int): Number of segmentation blocks for the encoding sequence.
            gamma (float): Scaling constant for the global encoding in the first R_y rotation.
            delta (float): Scaling constant for the local encoding in the R_z rotation.
            kappa (float): Scaling constant for the blended rotation (global + local) in the second R_y rotation.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing global encoding.
                                        If None, a default matrix of ones is used.
            adaptive_group_size (int): Size of the adaptive overlapping group for local encoding.
            adaptive_group_overlap (int): Overlap size between consecutive adaptive groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_opt: int = n_opt
        self.gamma: float = gamma
        self.delta: float = delta
        self.kappa: float = kappa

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
        Construct the quantum circuit for the Cascade Adaptive Blending Encoder with Optimized Calibration feature map.

        For each segmentation block l (from 1 to n_opt):
          1. For each qubit i, compute:
             - Global encoding: φ^(g)_i = Σ_{j=1}^{80} W[i,j] * x[j].
             - Local encoding: φ^(l)_i = Σ_{j ∈ G_i} x[j].
          2. Apply three consecutive rotations on each qubit:
             a. R_y(γ * φ^(g)_i) for capturing the global trend.
             b. R_z(δ * φ^(l)_i) for encoding local features.
             c. R_y(κ * (φ^(g)_i + φ^(l)_i)) for blending the global and local contributions.
          3. Apply a ladder entanglement layer by linking adjacent qubits using CNOT gates.
          4. Apply a profile-optimized bridging layer by sorting qubits based on their local encoding values and pairing adjacent qubits using CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        for l in range(self.n_opt):
            local_encodings = []  # Store local encoding values for bridging layer
            # Apply the three-stage rotational encoding on each qubit
            for i in range(self.n_qubits):
                # Global encoding: φ^(g)_i
                phi_global = np.dot(self.weight_matrix[i], x)

                # Local encoding: φ^(l)_i
                group_indices = self.adaptive_groups[i]
                phi_local = sum(x[j] for j in group_indices)
                local_encodings.append(phi_local)

                # Apply three-stage rotations in sequence
                # 1. R_y rotation based on global encoding
                qml.RY(phi=self.gamma * phi_global, wires=[i])
                # 2. R_z rotation based on local encoding
                qml.RZ(phi=self.delta * phi_local, wires=[i])
                # 3. R_y rotation to blend global and local encodings
                qml.RY(phi=self.kappa * (phi_global + phi_local), wires=[i])

            # Ladder entanglement layer: link adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # Profile-optimized bridging layer:
            # Sort qubits based on their local encoding values and pair adjacent qubits
            local_encodings_array = np.array(local_encodings)
            sorted_indices = np.argsort(local_encodings_array)
            for j in range(0, self.n_qubits - 1, 2):
                control = int(sorted_indices[j])
                target = int(sorted_indices[j + 1])
                qml.CNOT(wires=[control, target])
