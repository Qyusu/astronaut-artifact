import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class AdjacentCrossEntangledMap(BaseFeatureMap):
    """
    Adjacent Cross-Entangled Map with Targeted Reordering feature map.

    This quantum feature map encodes an 80-dimensional input (obtained via PCA on MNIST) into a 10-qubit circuit.
    The encoding is performed in 8 layers (each embedding 10 features), with the following operations per layer:
      1. (Optional) A fixed pre-encoding permutation P is applied to the input vector. If not provided, the identity is used.
      2. For each layer l (1-indexed):
           - A rotation is applied on each qubit with an angle = c_l * 2π * feature, where c_l is a layer-specific scaling factor.
           - The rotation basis is chosen cyclically:
                 R_y if l mod 3 = 1,
                 R_z if l mod 3 = 2,
                 R_x if l mod 3 = 0.
      3. Intra-layer entanglement is then applied:
           - For odd-numbered layers, a ring (cyclic) entanglement is implemented using CNOT gates between qubit i and qubit (i+1) mod n_qubits.
           - For even-numbered layers, a fully connected bipartite entanglement is implemented by splitting the qubits into two groups
             (first half and second half) and applying CNOT gates between every pair of qubits from the two groups.
      4. Finally, if not in the last layer, an adjacent cross-layer entanglement block is applied. This block uses fixed controlled-phase
         gates (with phase adjacent_cross_phase) connecting pairs of qubits across two halves of the register, which serves as a proxy
         for connecting corresponding qubits between adjacent layers. 

    The overall state |Φ(x)⟩ produced by this circuit is used to compute the kernel
         K(x,x') = |⟨Φ(x)|Φ(x')⟩|²
    for QSVM classification.

    Hyperparameters:
      n_qubits           : Number of qubits in the circuit (default = 10).
      n_layers           : Number of layers (default = 8, implying 80 features in total, 10 per layer).
      scaling_factors    : List of layer-specific scaling factors cₗ. If not provided, defaults to 1.0 for each layer.
      permutation        : A fixed permutation (as a numpy array) of the input indices (length n_layers*10 = 80).
                           This represents targeted reordering based on PCA-derived correlations. Defaults to identity.
      adjacent_cross_phase: Fixed phase (in radians) for the controlled-phase gates in the adjacent cross-layer entanglement block.
                           Default is π/8.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8,
                 scaling_factors: Optional[List[float]] = None,
                 permutation: Optional[np.ndarray] = None,
                 adjacent_cross_phase: float = np.pi / 8) -> None:
        """
        Initialize the Adjacent Cross-Entangled Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (each with 10 features). Default is 8.
            scaling_factors (Optional[List[float]]): A list of scaling factors for each layer. Defaults to [1.0] * n_layers.
            permutation (Optional[np.ndarray]): A permutation array of length n_layers*10 (80) for reordering input features.
                                                Defaults to identity if not provided.
            adjacent_cross_phase (float): Fixed phase for adjacent cross-layer entanglement. Default is π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.features_per_layer: int = 10  # Each layer encodes 10 features
        total_features = self.n_layers * self.features_per_layer

        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * self.n_layers
        else:
            if len(scaling_factors) != self.n_layers:
                raise ValueError(f"scaling_factors must have length equal to n_layers ({self.n_layers})")
            self.scaling_factors = scaling_factors

        # Set the permutation for targeted reordering of input features
        if permutation is None:
            self.permutation: np.ndarray = np.arange(total_features)
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"Permutation must have length equal to total features ({total_features})")
            self.permutation = permutation

        self.adjacent_cross_phase: float = adjacent_cross_phase

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adjacent Cross-Entangled Map feature map.

        The input vector x (of shape (n_layers*features_per_layer,), typically (80,)) is first reordered using the fixed
        permutation P (targeted reordering). Then, the circuit processes the input in layers. For each layer:
          - A rotation gate is applied to each qubit with an angle = cₗ * 2π * (P(x)[index]). The rotation gate
            is chosen cyclically: R_y if (l mod 3 == 1), R_z if (l mod 3 == 2), R_x if (l mod 3 == 0).
          - Intra-layer entanglement is applied: ring entanglement (using CNOT gates) for odd-numbered layers,
            and fully connected bipartite entanglement for even-numbered layers.
          - If not the last layer, an adjacent cross-layer entanglement block is applied using fixed controlled-phase gates
            connecting pairs of qubits from the first and second halves of the register.

        Args:
            x (np.ndarray): Input vector of shape (n_layers*features_per_layer,), e.g. (80,).
        """
        total_features = self.n_layers * self.features_per_layer
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, got {x.shape[0]} instead.")

        # Apply fixed pre-encoding permutation (targeted reordering) to the input
        x_permuted = x[self.permutation]

        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            layer_index = layer + 1  # Convert to 1-indexing for clarity

            # Choose the rotation gate based on the cyclic pattern
            if layer_index % 3 == 1:
                rotation_gate = qml.RY
            elif layer_index % 3 == 2:
                rotation_gate = qml.RZ
            else:  # layer_index % 3 == 0
                rotation_gate = qml.RX

            # Apply rotation gate to each qubit with layer-specific scaling factor
            for qubit in range(self.n_qubits):
                feature_value = x_permuted[start_idx + qubit]
                angle = self.scaling_factors[layer] * 2 * np.pi * feature_value
                rotation_gate(phi=angle, wires=[qubit])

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

            # Adjacent cross-layer entanglement block: only if not the last layer
            if layer < self.n_layers - 1:
                # Connect corresponding qubits between the two halves as a proxy for adjacent layer correspondence
                half = self.n_qubits // 2
                for i in range(half):
                    qml.ControlledPhaseShift(phi=self.adjacent_cross_phase, wires=[i, i + half])
