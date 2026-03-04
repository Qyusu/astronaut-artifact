import numpy as np
import pennylane as qml
from pennylane.templates import QFT
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class DataDrivenVariableGroupingGlobalMixer(BaseFeatureMap):
    """
    Data-Driven Variable Grouping with Global Mixer feature map.

    This feature map performs a fixed pre-encoding reordering of the 80-dimensional input vector x using a
    predetermined permutation P (derived from PCA correlations and explained variances).
    The permuted input is then divided into variable-sized groups. For example, the default grouping is
    [12, 10, 8, 14, 8, 10, 8, 10] (which sums to 80). Each group is embedded into a layer corresponding to 10 qubits.
    If a group has fewer than 10 features, the layer is padded with zeros to maintain 10 qubit rotations. An optional
    masking mechanism can be applied to the padded qubits. Within each layer l (1-indexed):
      - Each of the 10 qubits is rotated via a fixed rotation gate R_axis^(l) with an angle = c_l * 2π * feature_value,
        where c_l is a layer-specific scaling factor and R_axis^(l) is chosen cyclically (R_y if l mod 3 = 1, R_z if l mod 3 = 2,
        R_x if l mod 3 = 0).
      - Intra-layer entanglement is applied: a ring (cyclic) entanglement (using CNOT gates) for odd-numbered layers,
        and a fully connected bipartite entanglement for even-numbered layers.
      - An adjacent cross-layer entanglement block is added (for all layers except the last) by applying fixed
        ControlledPhaseShift gates (with a preset phase) to foster inter-group interaction.
    Finally, a low-depth global entanglement block U_global is applied across all qubits. Optionally,
    a fixed mixing block U_mix can be applied before the global entanglement block.

    The resulting state |Φ(x)⟩ is used to compute the kernel
         K(x,x') = |⟨Φ(x)|Φ(x')⟩|²
    for QSVM classification.

    Hyperparameters:
      n_qubits           : Number of qubits (default = 10).
      group_sizes        : List of group sizes for variable grouping of the 80 features. Must sum to 80.
                           Default: [12, 10, 8, 14, 8, 10, 8, 10].
      scaling_factors    : List of layer-specific scaling factors cₗ. If not provided, defaults to 1.0 for each layer.
      permutation        : Fixed permutation (numpy array of shape (80,)) for pre-encoding reordering.
                           Defaults to the identity permutation.
      use_masking        : If True, applies a fixed masking (via a PhaseShift gate) to padded qubit positions.
                           Default is False.
      mask_phase         : Fixed phase angle applied to masked (padded) qubits (if use_masking is True).
                           Default is π/2.
      adjacent_cross_phase: Fixed phase (in radians) for controlled-phase gates connecting adjacent layers.
                           Default is π/16.
      apply_mixing_block : Whether to apply a preliminary global mixing block U_mix before the global entanglement.
                           Default is False.
      global_mix_phase   : Fixed phase angle for the mixing block U_mix (if applied).
                           Default is π/4.
      global_entanglement: Whether to apply a final global entanglement block U_global across all qubits.
                           Default is True (implemented using QFT).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 group_sizes: Optional[List[int]] = None,
                 scaling_factors: Optional[List[float]] = None,
                 permutation: Optional[np.ndarray] = None,
                 use_masking: bool = False,
                 mask_phase: float = np.pi / 2,
                 adjacent_cross_phase: float = np.pi / 16,
                 apply_mixing_block: bool = False,
                 global_mix_phase: float = np.pi / 4,
                 global_entanglement: bool = True) -> None:
        """Initialize the Data-Driven Variable Grouping with Global Mixer feature map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            group_sizes (Optional[List[int]]): List of group sizes for partitioning 80 features. Must sum to 80.
                                               Default is [12, 10, 8, 14, 8, 10, 8, 10].
            scaling_factors (Optional[List[float]]): List of scaling factors for each layer. Defaults to 1.0 for each layer.
            permutation (Optional[np.ndarray]): Permutation array of shape (80,) for reordering input features.
                                                Defaults to identity permutation if not provided.
            use_masking (bool): If True, applies a fixed masking operation on padded qubits. Default is False.
            mask_phase (float): Fixed phase for masking padded qubits. Default is π/2.
            adjacent_cross_phase (float): Fixed phase for adjacent cross-layer entanglement. Default is π/16.
            apply_mixing_block (bool): Whether to apply a global mixing block before global entanglement. Default is False.
            global_mix_phase (float): Fixed phase for the mixing block. Default is π/4.
            global_entanglement (bool): Whether to apply a final global entanglement block (QFT). Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.features_per_layer: int = 10  # each layer operates on 10 qubits

        # Set default group sizes if not provided; these must sum to 80
        if group_sizes is None:
            self.group_sizes: List[int] = [12, 10, 8, 14, 8, 10, 8, 10]
        else:
            if sum(group_sizes) != 80:
                raise ValueError(f"The sum of group_sizes must be 80. Got {sum(group_sizes)}.")
            self.group_sizes = group_sizes

        # The number of layers is determined by the number of groups
        self.n_layers: int = len(self.group_sizes)

        # Set scaling factors for each layer
        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * self.n_layers
        else:
            if len(scaling_factors) != self.n_layers:
                raise ValueError(f"scaling_factors must have length equal to the number of layers ({self.n_layers}).")
            self.scaling_factors = scaling_factors

        # Set permutation for pre-encoding reordering
        total_features = 80  # input is 80-dimensional
        if permutation is None:
            self.permutation: np.ndarray = np.arange(total_features)
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"Permutation must be of length {total_features}.")
            self.permutation = permutation

        self.use_masking: bool = use_masking
        self.mask_phase: float = mask_phase
        self.adjacent_cross_phase: float = adjacent_cross_phase
        self.apply_mixing_block: bool = apply_mixing_block
        self.global_mix_phase: float = global_mix_phase
        self.global_entanglement: bool = global_entanglement

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Data-Driven Variable Grouping with Global Mixer feature map.
        
        The input x (of shape (80,)) is first reordered using a fixed permutation P. It is then partitioned into groups
        according to group_sizes. Each group is mapped to a layer on 10 qubits. If the group has fewer than 10 features,
        the remaining qubits are padded with zeros (and optionally masked). For each layer:
          - A rotation is applied to each qubit with angle = cₗ * 2π * feature_value, where the rotation axis is chosen
            cyclically (R_y if (l mod 3 == 1), R_z if (l mod 3 == 2), R_x if (l mod 3 == 0)).
          - Intra-layer entanglement is applied:
                * Ring (cyclic CNOTs) for odd-numbered layers
                * Fully connected bipartite entanglement for even-numbered layers
          - If not the last layer, an adjacent cross-layer entanglement block is applied using fixed ControlledPhaseShift
            gates with phase adjacent_cross_phase.
        Finally, an optional global mixing block (U_mix) is applied followed by a global entanglement block (U_global) across all qubits.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            total_features = 80
            if x.shape[0] != total_features:
                raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]} instead.")

            # Apply fixed pre-encoding permutation
            x_permuted = x[self.permutation]

            # Split the permuted input into groups based on group_sizes
            start_idx = 0
            for layer in range(self.n_layers):
                group_size = self.group_sizes[layer]
                group_features = x_permuted[start_idx:start_idx + group_size]
                start_idx += group_size

                # If group has fewer than 10 features, pad with zeros; if more than 10, take the first 10
                if group_size < self.features_per_layer:
                    padded_features = np.zeros(self.features_per_layer)
                    padded_features[:group_size] = group_features
                else:
                    padded_features = group_features[:self.features_per_layer]

                # Determine the rotation gate based on the cyclic pattern using 1-indexed layer number
                layer_index = layer + 1
                if layer_index % 3 == 1:
                    rotation_gate = qml.RY
                elif layer_index % 3 == 2:
                    rotation_gate = qml.RZ
                else:
                    rotation_gate = qml.RX

                # Apply rotation gate for each qubit in the layer
                for qubit in range(self.n_qubits):
                    angle = self.scaling_factors[layer] * 2 * np.pi * padded_features[qubit]
                    rotation_gate(phi=angle, wires=[qubit])

                    # Apply masking to padded qubits if enabled
                    if self.use_masking and (qubit >= group_size):
                        qml.PhaseShift(phi=self.mask_phase, wires=[qubit])

                # Intra-layer entanglement
                if layer_index % 2 == 1:
                    # Odd-numbered layer: ring (cyclic) entanglement using CNOT gates
                    for i in range(self.n_qubits):
                        qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
                else:
                    # Even-numbered layer: fully connected bipartite entanglement
                    half = self.n_qubits // 2
                    group1 = list(range(0, half))
                    group2 = list(range(half, self.n_qubits))
                    for a in group1:
                        for b in group2:
                            qml.CNOT(wires=[a, b])

                # Adjacent cross-layer entanglement block (if not the last layer)
                if layer < self.n_layers - 1:
                    for i in range(self.n_qubits):
                        # Using an offset of 2 to differentiate from intra-layer patterns
                        qml.ControlledPhaseShift(phi=self.adjacent_cross_phase, wires=[i, (i + 2) % self.n_qubits])

            # Optional global mixing block U_mix
            if self.apply_mixing_block:
                for i in range(self.n_qubits):
                    qml.PhaseShift(phi=self.global_mix_phase, wires=[i])

            # Global entanglement block U_global implemented via QFT
            if self.global_entanglement:
                qml.templates.QFT(wires=list(range(self.n_qubits)))

    # End of feature_map method

# End of DataDrivenVariableGroupingGlobalMixer class


# Note: This class is intended to be used within a PennyLane QNode context.


if __name__ == "__main__":
    # A simple test circuit (for demonstration) might be set up here
    dev = qml.device('default.qubit', 10)  # Using a device with 10 wires labeled 0 to 9

    @qml.qnode(dev)
    def circuit(x):
        feature_map_instance = DataDrivenVariableGroupingGlobalMixer()
        feature_map_instance.feature_map(x)
        return [qml.expval(qml.PauliZ(i)) for i in range(10)]

    x_input = np.random.rand(80)
    print(circuit(x_input))


# The modifications made:
# 1. Replaced the unsupported qml.QFT() call with qml.templates.QFT(wires=list(range(n_qubits))) to ensure all wires are
#    explicitly used, which prevents the WireError on devices like lightning.qubit.
# 2. Wrapped the body of the feature_map method in a context manager to suppress numpy warnings (divide by zero,
#    overflow, and invalid value encountered in matmul).







