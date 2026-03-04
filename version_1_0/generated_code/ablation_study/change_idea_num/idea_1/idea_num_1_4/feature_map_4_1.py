import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class PermutationEnhancedMultiLayerMap(BaseFeatureMap):
    """
    Permutation-Enhanced Multi-Layer Map with Extended Cross-Layer Entanglement.

    This feature map first applies a fixed pre-processing step by permuting the 80-dimensional input vector
    using a predetermined linear operator P (here implemented as a fixed permutation). The permuted input
    P(x) is divided into 8 layers of 10 features each. Within each layer:
      1. For each qubit, a rotation gate is applied. The rotation angle for the j-th qubit in layer l is
         computed as: angle = cₗ * 2π * P(x)[10(l-1)+j], where cₗ is a layer-specific scaling factor.
      2. The rotation basis cycles through R_y, R_z, and R_x according to the layer index:
             - If (l mod 3 == 1): use R_y
             - If (l mod 3 == 2): use R_z
             - If (l mod 3 == 0): use R_x
      3. Immediately after the rotation, a non-trainable Hadamard gate is applied to each qubit to mix
         the basis representations.
      4. An intra-layer entanglement block is then applied:
             - For odd-numbered layers (1-indexed): a ring (cyclic) entanglement via CNOT gates
             - For even-numbered layers: a fully connected bipartite entanglement by splitting the qubits into two
               groups and applying CNOT gates between every pair from the different groups.
      5. Finally, an extended cross-layer entanglement block is inserted (for all layers except the last) that
         applies fixed ControlledPhaseShift gates with a preset phase to connect qubits according to selected
         offset patterns, thereby capturing longer-range correlations.

    The overall circuit transforms the input into a quantum state |Φ(x)⟩ which is used to compute the kernel
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|² for QSVM classification.

    Hyperparameters:
      n_qubits      : Number of qubits in the circuit (default = 10).
      n_layers      : Number of layers (default = 8, so total features = 80 with 10 features per layer).
      scaling_factors: Layer-specific scaling factors cₗ. If not provided, defaults to 1.0 for every layer.
      cross_phase   : Fixed phase (in radians) used in the controlled-phase gates for cross-layer entanglement (default = π/4).
      permutation   : A fixed permutation of the input indices (default is a reversed order permutation).
      ext_offsets   : List of integer offsets used in the extended cross-layer entanglement block (default = [2, 4]).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, 
                 scaling_factors: Optional[List[float]] = None, 
                 cross_phase: float = np.pi/4, 
                 permutation: Optional[np.ndarray] = None, 
                 ext_offsets: Optional[List[int]] = None) -> None:
        """Initialize the PermutationEnhancedMultiLayerMap feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers. Each layer embeds 10 features (total features = n_layers * 10).
            scaling_factors (Optional[List[float]]): A list of scaling factors for each layer. Defaults to [1.0]*n_layers.
            cross_phase (float): Fixed phase for the controlled-phase gates in the extended cross-layer entanglement block.
                                 Default is π/4.
            permutation (Optional[np.ndarray]): Fixed permutation for pre-processing the input vector. Must be of length n_layers*10.
                                                If None, defaults to a reversed order permutation.
            ext_offsets (Optional[List[int]]): List of offsets for cross-layer entanglement. If None, defaults to [2, 4].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = 10  # each layer encodes 10 features
        total_features = self.n_layers * self.features_per_layer

        # Set scaling factors for each layer
        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * self.n_layers
        else:
            if len(scaling_factors) != self.n_layers:
                raise ValueError(f"scaling_factors must have length equal to n_layers ({self.n_layers})")
            self.scaling_factors = scaling_factors

        self.cross_phase: float = cross_phase

        # Set permutation for pre-processing the input vector
        if permutation is None:
            # Default to a fixed reversed permutation
            self.permutation: np.ndarray = np.arange(total_features)[::-1]
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"Permutation length must be equal to total features ({total_features})")
            self.permutation = permutation

        # Set the offsets used in the extended cross-layer entanglement block
        if ext_offsets is None:
            self.ext_offsets: List[int] = [2, 4]
        else:
            self.ext_offsets = ext_offsets

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation-Enhanced Multi-Layer Map.

        The input x (of shape (n_layers * features_per_layer,), typically (80,)) is first permuted using a fixed
        linear transformation P. The permuted input is then divided into layers, and for each layer the following
        operations are applied on the qubits:
          1. Rotation embedding with a layer-specific scaling factor and cyclic rotation basis (R_y, R_z, R_x).
          2. A Hadamard gate on each qubit for basis mixing.
          3. Intra-layer entanglement: ring entanglement for odd-numbered layers, and fully connected bipartite
             entanglement for even-numbered layers.
          4. An extended cross-layer entanglement block (for all layers except the last) that applies fixed
             ControlledPhaseShift gates with predetermined offsets and phase.

        Args:
            x (np.ndarray): Input data vector of shape (n_layers*features_per_layer,), e.g. (80,).
        """
        total_features = self.n_layers * self.features_per_layer
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]} instead.")

        # Apply fixed pre-processing (permutation) to the input
        x_permuted = x[self.permutation]

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            layer_index = layer + 1  # 1-indexed layer number

            # Apply rotation and Hadamard on each qubit
            for qubit in range(self.n_qubits):
                feature_val = x_permuted[start_idx + qubit]
                angle = self.scaling_factors[layer] * 2 * np.pi * feature_val

                # Select rotation gate based on cyclic pattern: R_y, R_z, R_x
                if layer_index % 3 == 1:
                    qml.RY(phi=angle, wires=[qubit])
                elif layer_index % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:  # layer_index % 3 == 0
                    qml.RX(phi=angle, wires=[qubit])

                # Apply a non-trainable Hadamard gate for basis mixing
                qml.Hadamard(wires=[qubit])

            # Intra-layer entanglement block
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

            # Extended cross-layer entanglement block (if not the last layer)
            if layer < self.n_layers - 1:
                for i in range(self.n_qubits):
                    for offset in self.ext_offsets:
                        qml.ControlledPhaseShift(phi=self.cross_phase, wires=[i, (i + offset) % self.n_qubits])
