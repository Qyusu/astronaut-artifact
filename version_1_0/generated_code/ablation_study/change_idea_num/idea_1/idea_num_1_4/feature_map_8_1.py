import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class VarianceOptimizedGlobalMixerMap(BaseFeatureMap):
    """
    Variance-Optimized Global Mixer Map feature map.

    This feature map processes an 80-dimensional PCA-reduced input by first uniformly partitioning it into 8 groups of 10
    features each. A fixed pre-encoding permutation (based on PCA eigenvalue ranking) reorders the features and a fixed
    transformation (implemented here as a Fourier-inspired transform) is applied to each group. For group l, the rotation
    angles are computed as:

         angle = c_l * 2π * [P_H(x)]_{j}

    where c_l is a PCA-informed scaling factor, and [P_H(x)] is the pre-transformed (via permutation and fixed
    transform) output of the input. The rotation axis R_opt^(l) is chosen according to the variance level of group l:
       - High variance: use R_y
       - Moderate variance: use R_z
       - Low variance: use R_x

    Intra-group entanglement is applied using a ring structure for odd-numbered groups and a fully connected bipartite
    entanglement for even-numbered groups. In addition, fixed controlled-phase gates are applied between adjacent groups.
    Finally, a low-depth global entanglement block with a sparse controlled-phase architecture (using a fixed phase
    connection between qubits with an offset of 5) is applied to capture long-range correlations.

    The resulting state |Φ(x)⟩ is used to compute the kernel

         K(x,x') = |⟨Φ(x)|Φ(x')⟩|²

    for QSVM classification.

    Hyperparameters:
      n_qubits            : Number of qubits in the circuit (default = 10).
      scaling_factors     : List of 8 layer-specific scaling factors cₗ. Defaults to [1.0, 1.0, ..., 1.0].
      variance_levels     : List of 8 strings specifying the variance level for each group. Allowed values are
                             'high', 'moderate', and 'low'.
                             Default: ['high', 'moderate', 'low', 'high', 'moderate', 'low', 'high', 'moderate'].
      permutation         : Fixed permutation (numpy array of shape (80,)) for reordering the input features.
                             Defaults to the identity permutation.
      adjacent_cross_phase: Fixed phase (in radians) for controlled-phase gates between adjacent groups. Default is π/16.
      global_phase        : Fixed phase (in radians) for the final global entanglement block. Default is π/8.
      pre_transform       : Fixed transformation matrix (of shape (10,10)) applied to each group.
                             Defaults to a Fourier-inspired matrix.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 scaling_factors: Optional[List[float]] = None,
                 variance_levels: Optional[List[str]] = None,
                 permutation: Optional[np.ndarray] = None,
                 adjacent_cross_phase: float = np.pi / 16,
                 global_phase: float = np.pi / 8,
                 pre_transform: Optional[np.ndarray] = None) -> None:
        """Initialize the Variance-Optimized Global Mixer Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling_factors (Optional[List[float]]): List of 8 scaling factors (one per group). Defaults to [1.0]*8.
            variance_levels (Optional[List[str]]): List of 8 variance levels ('high', 'moderate', or 'low').
                                                   Default is ['high', 'moderate', 'low', 'high', 'moderate', 'low', 'high', 'moderate'].
            permutation (Optional[np.ndarray]): Permutation array of shape (80,) for reordering input features.
                                                Defaults to identity.
            adjacent_cross_phase (float): Phase for adjacent group entanglement. Default is π/16.
            global_phase (float): Phase for global entanglement block. Default is π/8.
            pre_transform (Optional[np.ndarray]): Transformation matrix of shape (10,10) applied to each group.
                                                  Defaults to a Fourier-inspired transform matrix.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits  # Should be 10
        self.n_groups: int = 8  # Uniform grouping into 8 groups of 10 features

        # Set scaling factors
        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * self.n_groups
        else:
            if len(scaling_factors) != self.n_groups:
                raise ValueError(f"scaling_factors must have length {self.n_groups}.")
            self.scaling_factors = scaling_factors

        # Set variance levels
        if variance_levels is None:
            self.variance_levels: List[str] = ['high', 'moderate', 'low', 'high', 'moderate', 'low', 'high', 'moderate']
        else:
            if len(variance_levels) != self.n_groups:
                raise ValueError(f"variance_levels must have length {self.n_groups}.")
            for level in variance_levels:
                if level not in ['high', 'moderate', 'low']:
                    raise ValueError("Each variance level must be 'high', 'moderate', or 'low'.")
            self.variance_levels = variance_levels

        # Set permutation for pre-encoding reordering
        total_features = 80
        if permutation is None:
            self.permutation: np.ndarray = np.arange(total_features)
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"Permutation must have length {total_features}.")
            self.permutation = permutation

        self.adjacent_cross_phase: float = adjacent_cross_phase
        self.global_phase: float = global_phase

        # Set pre_transform matrix for fixed transformation on each group
        if pre_transform is None:
            self.pre_transform = self._build_pre_transform(self.n_qubits)
        else:
            if pre_transform.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"pre_transform must be of shape ({self.n_qubits}, {self.n_qubits}).")
            self.pre_transform = pre_transform

    @staticmethod
    def _build_pre_transform(n: int) -> np.ndarray:
        """Build a fixed Fourier-inspired transformation matrix of shape (n, n).

        Each element is computed as cos(2π * i * j / n) normalized by 1/sqrt(n).
        """
        F = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                F[i, j] = np.cos(2 * np.pi * i * j / n)
        F = F / np.sqrt(n)
        return F

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Optimized Global Mixer Map feature map.

        The 80-dimensional input x is first reordered using a fixed permutation. It is then uniformly partitioned into 8 groups
        (each of 10 features). For each group l (1-indexed):
          1. The 10 features are transformed via a fixed pre_transform matrix: y = pre_transform × group_vector.
          2. The rotation gate is chosen based on the variance level of the group:
                 'high'      -> R_y
                 'moderate'  -> R_z
                 'low'       -> R_x
          3. Each qubit is rotated by an angle = c_l × 2π × (y_j).
          4. Intra-group entanglement is applied: a ring (cyclic CNOT) for odd groups, and a fully connected bipartite entanglement for even groups.
          5. For all groups except the last, an adjacent group entanglement block is applied using fixed ControlledPhaseShift gates.
        Finally, a global entanglement block (sparse controlled-phase connections) is applied across all qubits.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        total_features = 80
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]} instead.")

        # Apply fixed pre-encoding permutation
        x_permuted = x[self.permutation]

        # Process each group (uniform groups of 10 features)
        for group in range(self.n_groups):
            start_idx = group * self.n_qubits
            # Extract group features (10 features per group)
            group_features = x_permuted[start_idx:start_idx + self.n_qubits]
            
            # Apply fixed pre-transform to the group features
            transformed_features = np.dot(self.pre_transform, group_features)

            # Determine rotation gate based on variance level
            # 'high' -> R_y, 'moderate' -> R_z, 'low' -> R_x
            level = self.variance_levels[group]
            if level == 'high':
                rotation_gate = qml.RY
            elif level == 'moderate':
                rotation_gate = qml.RZ
            elif level == 'low':
                rotation_gate = qml.RX
            else:
                # Fallback rotation gate
                rotation_gate = qml.RY

            # Apply rotation encoding to each qubit in the group
            for qubit in range(self.n_qubits):
                angle = self.scaling_factors[group] * 2 * np.pi * transformed_features[qubit]
                rotation_gate(phi=angle, wires=[qubit])

            # Intra-group entanglement
            # Odd-numbered groups: ring (cyclic CNOT)
            # Even-numbered groups: fully connected bipartite entanglement
            group_index = group + 1  # 1-indexed
            if group_index % 2 == 1:
                # Ring entanglement
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Fully connected bipartite entanglement
                half = self.n_qubits // 2
                for a in range(0, half):
                    for b in range(half, self.n_qubits):
                        qml.CNOT(wires=[a, b])

            # Adjacent group entanglement (if not the last group)
            if group < self.n_groups - 1:
                for i in range(self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.adjacent_cross_phase, wires=[i, (i + 2) % self.n_qubits])

        # Final global entanglement block: sparse controlled-phase connections
        for i in range(self.n_qubits):
            qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, (i + 5) % self.n_qubits])
