import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class AdaptiveGlobalMixerWithRefinedScaling(BaseFeatureMap):
    """
    Adaptive Global Mixer with Refined Scaling feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by uniformly partitioning it into 8 groups of 10 features.
    A fixed pre-encoding permutation (based on PCA eigenvalue ranking) reorders the features to group highly correlated
    ones together. Within each group, features are encoded via fixed rotation gates. The rotation angle for each qubit
    is computed as:

         angle = c_l^(norm) * 2π * x

    where c_l^(norm) is a robustly normalized scaling factor for group l, obtained by dividing a provided scaling factor
    by the interquartile range (IQR) of the group’s features (with a small epsilon to avoid division by zero).
    The rotation axis is selected adaptively based on the group’s variance:
      - High variance (>= variance_threshold_high): use R_y
      - Moderate variance (>= variance_threshold_low): use R_z
      - Low variance (< variance_threshold_low): use R_x

    Intra-group entanglement is implemented with a ring structure for odd-numbered groups and a fully connected
    bipartite entanglement for even-numbered groups. Additionally, fixed controlled-phase gates are applied between
    adjacent groups to capture local correlations. Finally, a low-depth global entanglement block with ultra-sparse,
    hardware-aware connections is applied to capture long-range correlations.

    The overall state |Φ(x)⟩ produced by this circuit is used to compute the kernel

         K(x, x') = |⟨Φ(x)|Φ(x')⟩|²

    for QSVM classification.

    Hyperparameters:
      n_qubits             : Number of qubits (default = 10).
      scaling_factors      : List of 8 layer-specific scaling factors. Defaults to [1.0, 1.0, ..., 1.0].
      permutation          : Fixed permutation (numpy array of shape (80,)) for reordering input features.
                             Defaults to the identity permutation.
      variance_threshold_high : Variance threshold to choose high-variance encoding (default = 0.02).
      variance_threshold_low  : Variance threshold to choose moderate vs low variance (default = 0.005).
      adjacent_phase       : Fixed phase (in radians) for adjacent group entanglement (default = π/16).
      global_phase         : Fixed phase (in radians) for the final global entanglement block (default = π/8).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 scaling_factors: Optional[List[float]] = None,
                 permutation: Optional[np.ndarray] = None,
                 variance_threshold_high: float = 0.02,
                 variance_threshold_low: float = 0.005,
                 adjacent_phase: float = np.pi / 16,
                 global_phase: float = np.pi / 8) -> None:
        """Initialize the Adaptive Global Mixer with Refined Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling_factors (Optional[List[float]]): List of 8 scaling factors, one per group. Defaults to [1.0]*8.
            permutation (Optional[np.ndarray]): Permutation array of shape (80,) for reordering input features.
                                                Defaults to the identity permutation.
            variance_threshold_high (float): Threshold for high variance. Default is 0.02.
            variance_threshold_low (float): Threshold for moderate variance. Default is 0.005.
            adjacent_phase (float): Phase for adjacent group entanglement. Default is π/16.
            global_phase (float): Phase for the global entanglement block. Default is π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits  # Expected to be 10 for the simulator
        self.n_groups: int = 8         # Uniformly partition 80 features into 8 groups

        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * self.n_groups
        else:
            if len(scaling_factors) != self.n_groups:
                raise ValueError(f"scaling_factors must have length {self.n_groups}.")
            self.scaling_factors = scaling_factors

        # Set permutation for pre-encoding reordering
        total_features = 80
        if permutation is None:
            self.permutation: np.ndarray = np.arange(total_features)
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"Permutation must have length {total_features}.")
            self.permutation = permutation

        self.variance_threshold_high: float = variance_threshold_high
        self.variance_threshold_low: float = variance_threshold_low
        self.adjacent_phase: float = adjacent_phase
        self.global_phase: float = global_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Global Mixer with Refined Scaling feature map.

        The 80-dimensional input x is first reordered using a fixed permutation. It is then uniformly partitioned into 8 groups
        (each with 10 features). For each group l (1-indexed):
          1. Compute a robust scaling factor using the interquartile range (IQR) of the group features:
               c_l^(norm) = (provided scaling factor) / (IQR + ε)
             where ε is a small constant to prevent division by zero.
          2. Compute the group's variance and select the rotation axis adaptively:
                 - If variance >= variance_threshold_high: use R_y
                 - Else if variance >= variance_threshold_low: use R_z
                 - Otherwise: use R_x
          3. Apply the chosen rotation gate to each qubit in the group with angle = c_l^(norm) * 2π * feature_value.
          4. Apply intra-group entanglement:
                 - For odd-numbered groups: a ring entanglement using cyclic CNOT gates.
                 - For even-numbered groups: a fully connected bipartite entanglement by splitting qubits into two halves.
          5. If the group is not the last, apply fixed controlled-phase gates for adjacent group entanglement.
        Finally, apply a global entanglement block with ultra-sparse controlled-phase connections across qubits.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        total_features = 80
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]} instead.")

        # Apply fixed pre-encoding permutation
        x_permuted = x[self.permutation]
        epsilon = 1e-6

        # Process each group (each group has 10 features)
        for group in range(self.n_groups):
            start_idx = group * self.n_qubits
            group_features = x_permuted[start_idx:start_idx + self.n_qubits]

            # Compute interquartile range (IQR) for robust normalization
            q75 = np.percentile(group_features, 75)
            q25 = np.percentile(group_features, 25)
            iqr = q75 - q25
            refined_scaling = self.scaling_factors[group] / (iqr + epsilon)

            # Compute variance of the current group
            group_var = np.var(group_features)

            # Select rotation gate based on variance thresholds
            if group_var >= self.variance_threshold_high:
                rotation_gate = qml.RY
            elif group_var >= self.variance_threshold_low:
                rotation_gate = qml.RZ
            else:
                rotation_gate = qml.RX

            # Apply rotation encoding for each qubit in the group
            for qubit in range(self.n_qubits):
                angle = refined_scaling * 2 * np.pi * group_features[qubit]
                rotation_gate(phi=angle, wires=[qubit])

            # Intra-group entanglement
            group_index = group + 1  # 1-indexed group number
            if group_index % 2 == 1:
                # Odd-numbered group: ring entanglement (cyclic CNOT)
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Even-numbered group: fully connected bipartite entanglement
                half = self.n_qubits // 2
                for a in range(0, half):
                    for b in range(half, self.n_qubits):
                        qml.CNOT(wires=[a, b])

            # Apply adjacent group entanglement if not the last group
            if group < self.n_groups - 1:
                for i in range(self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.adjacent_phase, wires=[i, (i + 2) % self.n_qubits])

        # Final global entanglement block: ultra-sparse controlled-phase connections
        for i in range(self.n_qubits):
            qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, (i + 5) % self.n_qubits])
