import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed
from typing import Optional, List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Weighted Alternating Encoder with Profile-Optimized Bridging Feature Map

    This feature map encodes an 80-dimensional pre-normalized input into a quantum circuit on n_qubits (typically 10).
    For each qubit i, two encoding components are computed:
      - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i, j] * x[j]
      - Local encoding:  φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j], where Gᵢ is an overlapping group of features determined offline.

    In each segmentation block (with depth n_opt), the following three rotations are applied to every qubit i:
      1. An R_y rotation with angle γ * φ^(g)_i
      2. An R_z rotation with angle δ * φ^(l)_i
      3. A second R_y rotation with angle κ * (φ^(g)_i + φ^(l)_i)

    After the per-qubit rotations, the circuit applies two entanglement layers:
      - A ladder entanglement layer that couples adjacent qubits using CNOT gates.
      - A profile-optimized bridging layer that connects qubits with similar local statistical profiles as pre-determined offline.

    The overall action per segmentation block is given by:
      U = U_{bridge}^{(profile)} U_{ladder} (⊗_{i=1}^{n_qubits}[R_y(γ φ^(g)_i) R_z(δ φ^(l)_i) R_y(κ (φ^(g)_i+φ^(l)_i)])

    The hyperparameters γ, δ, and κ, the fixed weight matrix W, and the definition of the overlapping groups {Gᵢ} are set via offline calibration.
    """

    def __init__(self,
                 n_qubits: int,
                 n_opt: int = 2,
                 gamma: float = 1.0,
                 delta: float = 1.0,
                 kappa: float = 1.0,
                 weight_matrix: Optional[np.ndarray] = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2,
                 bridge_pairs: Optional[List[Tuple[int, int]]] = None
                 ) -> None:
        """
        Initialize the Weighted Alternating Encoder with Profile-Optimized Bridging feature map.

        Args:
            n_qubits (int): Number of qubits to be used (e.g., 10 for the simulator).
            n_opt (int): Number of segmentation blocks to repeat the encoding sequence.
            gamma (float): Scaling factor for the global encoding in the first R_y rotation.
            delta (float): Scaling factor for the local encoding in the R_z rotation.
            kappa (float): Scaling factor for the blended encoding in the second R_y rotation.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing global encoding.
                                        If None, a default matrix of ones is used.
            adaptive_group_size (int): Size of the overlapping feature group for local encoding.
            adaptive_group_overlap (int): Overlap between consecutive groups.
            bridge_pairs (List[Tuple[int, int]]): Predefined list of qubit pairs for the profile-optimized bridging layer.
                                                  If None, a default pairing is computed (suitable for even n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_opt: int = n_opt
        self.gamma: float = gamma
        self.delta: float = delta
        self.kappa: float = kappa
        self.adaptive_group_size: int = adaptive_group_size
        self.adaptive_group_overlap: int = adaptive_group_overlap

        # Initialize the fixed weight matrix; if None, use a default matrix of ones with shape (n_qubits, 80)
        if weight_matrix is None:
            self.weight_matrix = np.ones((n_qubits, 80))
        else:
            self.weight_matrix = weight_matrix

        # Determine overlapping adaptive groups using a sliding window approach
        self.adaptive_groups: List[List[int]] = []
        step = max(1, self.adaptive_group_size - self.adaptive_group_overlap)
        for i in range(n_qubits):
            start = i * step
            end = start + self.adaptive_group_size
            if end > 80:
                end = 80
            group = list(range(start, end))
            self.adaptive_groups.append(group)

        # Define bridging pairs for the profile-optimized bridging layer
        # If not provided, a default pairing is used; for even number of qubits, pair qubit i with qubit (i + n_qubits/2)
        if bridge_pairs is None:
            if n_qubits % 2 == 0:
                half = n_qubits // 2
                self.bridge_pairs = [(i, i + half) for i in range(half)]
            else:
                # For odd number of qubits, pair first floor(n/2) with the next ones (this is a simple default)
                half = n_qubits // 2
                self.bridge_pairs = [(i, (i + half + 1) % n_qubits) for i in range(half)]
        else:
            self.bridge_pairs = bridge_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Weighted Alternating Encoder with Profile-Optimized Bridging feature map.

        For each segmentation block (l from 1 to n_opt):
          1. For each qubit i, compute:
             - Global encoding: φ^(g)_i = Σ₍j=1₎⁸⁰ W[i, j] * x[j]
             - Local encoding: φ^(l)_i = Σ₍j ∈ Gᵢ₎ x[j]
          2. Apply a three-stage rotation sequence on qubit i:
             - R_y rotation with angle (gamma * φ^(g)_i)
             - R_z rotation with angle (delta * φ^(l)_i)
             - R_y rotation with angle (kappa * (φ^(g)_i + φ^(l)_i))
          3. Apply a ladder entanglement layer by connecting adjacent qubits with CNOT gates.
          4. Apply a profile-optimized bridging layer by adding CNOT gates between the predefined bridging pairs.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        for l in range(self.n_opt):
            # Apply the alternating rotation sequence for each qubit
            for i in range(self.n_qubits):
                # Compute the global encoding as a weighted sum over all 80 features
                phi_global = np.dot(self.weight_matrix[i], x)

                # Compute the local encoding as a sum over features in the adaptive (overlapping) group
                group_indices = self.adaptive_groups[i]
                phi_local = sum(x[j] for j in group_indices)

                # First rotation: R_y using the scaled global encoding
                qml.RY(phi=self.gamma * phi_global, wires=[i])
                
                # Second rotation: R_z using the scaled local encoding
                qml.RZ(phi=self.delta * phi_local, wires=[i])
                
                # Third rotation: R_y using the scaled sum of global and local encodings
                qml.RY(phi=self.kappa * (phi_global + phi_local), wires=[i])

            # Ladder entanglement layer: apply CNOT gates between each pair of adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # Profile-optimized bridging layer: apply CNOT gates for each predefined bridging pair
            for (control, target) in self.bridge_pairs:
                qml.CNOT(wires=[control, target])
