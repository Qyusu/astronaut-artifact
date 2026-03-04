import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class UniformCyclicMappingWithAdjacentEntanglement(BaseFeatureMap):
    """
    Uniform Cyclic Mapping with Adjacent Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by uniformly partitioning it into eight groups of 10 features.
    A fixed pre-encoding permutation (based on PCA eigenvalue ranking) reorders the features so that highly correlated
    features are clustered together. In each group, the features are encoded onto 10 qubits via fixed rotation gates,
    where the rotation angle is computed as

         angle = c_l_fixed * 2π * x

    with c_l_fixed being a fixed scaling factor (derived linearly from the explained variance of group l).
    The rotation axis is assigned in a cyclic order such that:
         - If l mod 3 == 1: use R_y
         - If l mod 3 == 2: use R_z
         - If l mod 3 == 0: use R_x
    After the rotations, intra-group entanglement is applied:
         - For odd-numbered groups (1, 3, 5, ...): a ring entanglement is implemented using CNOT gates
         - For even-numbered groups (2, 4, 6, ...): a fully connected bipartite entanglement is applied by splitting
           the qubits into two halves and connecting them with CNOT gates.
    Additionally, for each group (except the last), an adjacent entanglement block is applied using fixed controlled-phase
    gates (with a phase c_adj) to capture inter-group correlations.

    The resulting quantum state |Φ(x)⟩ is used to compute the kernel

         K(x, x') = |⟨Φ(x)|Φ(x')⟩|²

    for QSVM classification.

    Hyperparameters:
      n_qubits       : Number of qubits in the circuit (default = 10).
      group_sizes    : List of group sizes for partitioning 80 features. Defaults to eight groups of 10 features each.
      scaling_factors: List of fixed scaling factors (c_l_fixed) for each group. Defaults to [1.0, 1.0, ..., 1.0] (8 elements).
      permutation    : Fixed permutation (numpy array of shape (80,)) for reordering input features. Defaults to the identity permutation.
      adjacent_phase : Fixed phase for controlled-phase gates between adjacent groups. Default is π/8.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 group_sizes: Optional[List[int]] = None,
                 scaling_factors: Optional[List[float]] = None,
                 permutation: Optional[np.ndarray] = None,
                 adjacent_phase: float = np.pi / 8) -> None:
        """Initialize the Uniform Cyclic Mapping with Adjacent Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            group_sizes (Optional[List[int]]): List of group sizes for partitioning 80 features. Defaults to [10]*8.
            scaling_factors (Optional[List[float]]): List of fixed scaling factors for each group. Defaults to [1.0]*8.
            permutation (Optional[np.ndarray]): Permutation array of shape (80,) for reordering input features.
                                            Defaults to identity permutation if not provided.
            adjacent_phase (float): Fixed phase for adjacent group entanglement. Default is π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Set group sizes; must sum to 80
        if group_sizes is None:
            self.group_sizes = [10] * 8
        else:
            if sum(group_sizes) != 80:
                raise ValueError(f"The sum of group_sizes must be 80, got {sum(group_sizes)}.")
            self.group_sizes = group_sizes

        # Number of groups is determined by the length of group_sizes
        self.n_groups = len(self.group_sizes)

        # Set scaling factors for each group
        if scaling_factors is None:
            self.scaling_factors = [1.0] * self.n_groups
        else:
            if len(scaling_factors) != self.n_groups:
                raise ValueError(f"scaling_factors must have length equal to the number of groups ({self.n_groups}).")
            self.scaling_factors = scaling_factors

        # Set permutation for pre-encoding reordering
        total_features = 80
        if permutation is None:
            self.permutation = np.arange(total_features)
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"Permutation must have length {total_features}.")
            self.permutation = permutation

        self.adjacent_phase = adjacent_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Cyclic Mapping with Adjacent Entanglement feature map.

        The 80-dimensional input x is first reordered using a fixed permutation, then uniformly partitioned into 8 groups
        (each of 10 features). For each group l (1-indexed):
          - The 10 features are encoded onto 10 qubits using fixed rotation gates, where the rotation angle is
                angle = c_l_fixed * 2π * x
            with c_l_fixed being the scaling factor for group l.
          - The rotation axis is chosen in a fixed cyclic order:
                if l mod 3 == 1: use R_y
                if l mod 3 == 2: use R_z
                if l mod 3 == 0: use R_x
          - Intra-group entanglement is applied:
                * For odd-numbered groups: ring entanglement via CNOT gates.
                * For even-numbered groups: fully connected bipartite entanglement by splitting the qubits into two halves.
          - If the group is not the last, an adjacent entanglement block is applied using fixed controlled-phase gates with
            phase = adjacent_phase to capture inter-group correlations.
        """
        total_features = 80
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]} instead.")

        # Apply fixed pre-encoding permutation
        x_permuted = x[self.permutation]

        for group in range(self.n_groups):
            start_idx = group * self.n_qubits
            # Extract features for the current group
            group_features = x_permuted[start_idx:start_idx + self.n_qubits]

            # Determine the rotation gate based on cyclic order
            group_index = group + 1  # 1-indexed
            if group_index % 3 == 1:
                rotation_gate = qml.RY
            elif group_index % 3 == 2:
                rotation_gate = qml.RZ
            else:
                rotation_gate = qml.RX

            # Apply rotation encoding for each qubit in the group
            for qubit in range(self.n_qubits):
                angle = self.scaling_factors[group] * 2 * np.pi * group_features[qubit]
                rotation_gate(phi=angle, wires=[qubit])

            # Intra-group entanglement
            if group_index % 2 == 1:
                # Odd-numbered group: ring entanglement using cyclic CNOT gates
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Even-numbered group: fully connected bipartite entanglement
                half = self.n_qubits // 2
                for a in range(0, half):
                    for b in range(half, self.n_qubits):
                        qml.CNOT(wires=[a, b])

            # Apply adjacent group entanglement if this is not the last group
            if group < self.n_groups - 1:
                for i in range(self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.adjacent_phase, wires=[i, (i + 2) % self.n_qubits])
