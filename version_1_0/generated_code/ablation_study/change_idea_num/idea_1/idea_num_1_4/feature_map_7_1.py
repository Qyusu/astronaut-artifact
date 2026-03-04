import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class UniformGroupingWithAdjacentCrossEntanglement(BaseFeatureMap):
    """
    Uniform Grouping with Adjacent Cross-Entanglement feature map.

    This feature map takes an 80-dimensional PCA-reduced MNIST input that is uniformly partitioned into 8 groups of 10 features.
    A fixed pre-encoding permutation (based on PCA eigenvalue ranking) reorders the features so that highly correlated
    values are grouped together. In each group (or layer), features are encoded on 10 qubits via fixed rotation gates.
    The rotation angle for each qubit is computed as:

         angle = c_l * 2π * x

    where c_l is a PCA-informed, layer-specific scaling factor. The rotation axis cycles among R_y, R_z, and R_x
    according to the layer number:
           - If l mod 3 == 1: use R_y
           - If l mod 3 == 2: use R_z
           - If l mod 3 == 0: use R_x
    After the rotations, intra-layer entanglement is applied:
         - For odd-numbered layers (1-indexed), a ring (cyclic) entanglement is implemented using CNOT gates
           connecting qubit i to qubit (i+1) mod n_qubits.
         - For even-numbered layers, a fully connected bipartite entanglement is applied by splitting the qubits into
           two halves and applying CNOT gates between every pair from different halves.
    Additionally, for each layer (except the last), fixed controlled-phase gates are applied to provide adjacent
    cross-layer entanglement, thereby reinforcing inter-group correlations. The overall quantum state |Φ(x)⟩ is then
    used to compute the kernel

         K(x, x') = |⟨Φ(x)|Φ(x')⟩|²

    for QSVM classification.

    Hyperparameters:
      n_qubits            : Number of qubits (default = 10).
      group_sizes         : List of group sizes for uniformly partitioning 80 features. Defaults to [10, 10, 10, 10, 10, 10, 10, 10].
      scaling_factors     : List of layer-specific scaling factors cₗ. Defaults to [1.0, 1.0, ..., 1.0] (8 elements).
      permutation         : Fixed permutation (numpy array of shape (80,)) for pre-encoding reordering. Defaults to identity.
      adjacent_cross_phase: Fixed phase (in radians) for controlled-phase gates between adjacent layers. Default is π/8.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 group_sizes: Optional[List[int]] = None,
                 scaling_factors: Optional[List[float]] = None,
                 permutation: Optional[np.ndarray] = None,
                 adjacent_cross_phase: float = np.pi/8) -> None:
        """Initialize the Uniform Grouping with Adjacent Cross-Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            group_sizes (Optional[List[int]]): List of group sizes. Must sum to 80. Defaults to [10]*8.
            scaling_factors (Optional[List[float]]): List of scaling factors for each layer. Defaults to [1.0]*8.
            permutation (Optional[np.ndarray]): Permutation array of shape (80,) for reordering input features. Defaults to identity.
            adjacent_cross_phase (float): Fixed phase for adjacent cross-layer entanglement. Default is π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set group sizes for uniform partitioning into 8 groups
        if group_sizes is None:
            self.group_sizes: List[int] = [10] * 8
        else:
            if sum(group_sizes) != 80:
                raise ValueError(f"The sum of group_sizes must be 80, got {sum(group_sizes)}.")
            self.group_sizes = group_sizes

        # Number of layers equals the number of groups
        self.n_layers: int = len(self.group_sizes)

        # Set scaling factors for each layer
        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * self.n_layers
        else:
            if len(scaling_factors) != self.n_layers:
                raise ValueError(f"scaling_factors must have length equal to the number of layers ({self.n_layers}).")
            self.scaling_factors = scaling_factors

        # Set permutation for pre-encoding reordering
        total_features = 80
        if permutation is None:
            self.permutation: np.ndarray = np.arange(total_features)
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"Permutation must have length {total_features}.")
            self.permutation = permutation

        self.adjacent_cross_phase: float = adjacent_cross_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Grouping with Adjacent Cross-Entanglement feature map.

        The input vector x (of shape (80,)) is first reordered using the fixed permutation. It is then uniformly partitioned
        into 8 groups. For each layer (group):
          - Each qubit is rotated by an angle = cₗ × 2π × (reordered feature), using a rotation axis chosen cyclically
            (R_y for layers where l mod 3 = 1, R_z for l mod 3 = 2, R_x for l mod 3 = 0).
          - Intra-layer entanglement is applied:
               * Ring entanglement via CNOT gates for odd-numbered layers (1-indexed).
               * Fully connected bipartite entanglement for even-numbered layers.
          - For all layers except the last, adjacent cross-layer entanglement is applied using fixed ControlledPhaseShift
            gates with phase equal to adjacent_cross_phase.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        total_features = 80
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]} instead.")

        # Apply fixed pre-encoding permutation
        x_permuted = x[self.permutation]

        for layer in range(self.n_layers):
            start_idx = layer * 10  # each group has 10 features
            layer_index = layer + 1  # 1-indexed layer number

            # Select rotation gate cyclically based on layer number
            if layer_index % 3 == 1:
                rotation_gate = qml.RY
            elif layer_index % 3 == 2:
                rotation_gate = qml.RZ
            else:  # layer_index % 3 == 0
                rotation_gate = qml.RX

            # Apply rotation encoding for each qubit in the group
            for qubit in range(self.n_qubits):
                angle = self.scaling_factors[layer] * 2 * np.pi * x_permuted[start_idx + qubit]
                rotation_gate(phi=angle, wires=[qubit])

            # Intra-layer entanglement
            if layer_index % 2 == 1:
                # Odd-numbered layer: ring (cyclic) entanglement using CNOT gates
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Even-numbered layer: fully connected bipartite entanglement
                half = self.n_qubits // 2
                for a in range(0, half):
                    for b in range(half, self.n_qubits):
                        qml.CNOT(wires=[a, b])

            # Adjacent cross-layer entanglement: apply only if not the last layer
            if layer < self.n_layers - 1:
                for i in range(self.n_qubits):
                    # Fixed controlled-phase gate with offset pattern to simulate cross-group connectivity
                    qml.ControlledPhaseShift(phi=self.adjacent_cross_phase, wires=[i, (i + 2) % self.n_qubits])
