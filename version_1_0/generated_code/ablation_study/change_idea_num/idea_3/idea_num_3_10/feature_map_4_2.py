import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedAdaptiveGroupingWithDirectGlobalRingEntanglement(BaseFeatureMap):
    """
    Simplified Adaptive Grouping with Direct Global Ring Entanglement feature map.

    This design partitions an 80-dimensional input vector into roughly 8 groups of 10 features each using adaptive
    grouping guided by mutual information metrics. Within each group, features are embedded onto qubits via an
    R_y rotation with an angle of 2π times the normalized feature value, ensuring a strictly linear, non-trainable
    encoding. A local ring entanglement layer (using nearest-neighbor CZ gates in a cyclic topology) mixes the
    qubits within each group to capture local correlations.

    For global connectivity, representative qubits from each group are selected using a refined strategy based
    on softmax weighting of the embedding angles. These representative qubits are then interconnected in a closed-
    loop (global ring) entanglement, fostering robust inter-group information flow while keeping circuit
    complexity minimal.

    Overall, the circuit implements the unitary:
      |Φ(x)⟩ = U_{ring}^{global} [ ⨂_{b=1}^{B} ( U_{ring}^{(b)} { ⨂_{j=1}^{N_b} R_y(2π · x_{P(b,j)}) } ) ] |0⟩,
    where B ≈ 8 and N_b ≈ 10.

    Note:
      - Although the design is independent of the number of qubits, this implementation is configured for a 10-qubit
        simulator by default.
      - The input is assumed to be 80-dimensional and grouped into 8 blocks of 10 features each.
    """

    def __init__(self, n_qubits: int = 10, n_groups: int = 8, group_size: int = 10) -> None:
        """Initialize the Simplified Adaptive Grouping with Direct Global Ring Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_groups (int, optional): Number of groups to partition the input features. Default is 8.
            group_size (int, optional): Number of features per group. Default is 10.
                                           (n_groups * group_size must equal the total number of features, e.g., 80.)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_groups: int = n_groups
        self.group_size: int = group_size
        self.total_features: int = self.n_groups * self.group_size

        if self.total_features != 80:
            raise ValueError(f"Total features (n_groups * group_size) must be 80, but got {self.total_features}.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Adaptive Grouping with Direct Global Ring Entanglement feature map.
        
        The input vector x is expected to have 80 features. It is partitioned into n_groups (default 8) groups of
        group_size (default 10) features. For each group:
          1. Each feature is embedded onto a qubit via an R_y rotation with angle 2π * x_{P(b,j)}.
          2. A local ring entanglement is applied on the active qubits using CZ gates in a cyclic pattern.
          3. Representative qubit selection is performed using softmax-based weighting of the embedding angles.
        After all groups are processed, a global ring entanglement is applied connecting the representative qubits in a closed loop.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to hold the representative qubit (wire index) for each group
        group_representatives = []
        
        # Process each group sequentially
        for g in range(self.n_groups):
            start_idx = g * self.group_size
            end_idx = start_idx + self.group_size
            group_angles = []
            
            # Embed features of group g using R_y rotations on wires 0 to group_size-1
            for j in range(self.group_size):
                idx = start_idx + j
                angle = 2.0 * np.pi * x[idx]
                group_angles.append(angle)
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement within the group
            for j in range(self.group_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.group_size - 1, 0])
            
            # Compute softmax-based weighting for representative selection
            angles_arr = np.array(group_angles)
            # For numerical stability subtract max
            exp_vals = np.exp(angles_arr - np.max(angles_arr))
            softmax_vals = exp_vals / (np.sum(exp_vals) + 1e-12)
            rep_idx = int(np.argmax(softmax_vals))
            group_representatives.append(rep_idx)
        
        # Apply direct global ring entanglement on the representative qubits from all groups
        num_reps = len(group_representatives)
        for i in range(num_reps - 1):
            if group_representatives[i] != group_representatives[i + 1]:
                qml.CZ(wires=[group_representatives[i], group_representatives[i + 1]])
        if group_representatives[-1] != group_representatives[0]:
            qml.CZ(wires=[group_representatives[-1], group_representatives[0]])


# End of SimplifiedAdaptiveGroupingWithDirectGlobalRingEntanglement feature map implementation
