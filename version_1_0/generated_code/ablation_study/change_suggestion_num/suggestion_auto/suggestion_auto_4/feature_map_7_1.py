import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ResidualSkipAlternatingAxisFeatureMap(BaseFeatureMap):
    """Residual Skip Alternating Axis Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced input into 8 layers of 10 features each.
    In each layer, a predetermined cyclic permutation is applied to reshuffle the feature ordering.
    Odd-numbered layers (1st, 3rd, etc.) encode features via R_y rotations, whereas even-numbered layers (2nd, 4th, etc.)
    use R_x rotations. Each rotation is applied with an angle equal to π multiplied by the normalized feature value.
    Following the rotation encoding, a full connectivity entanglement layer is applied by executing controlled-Z (CZ)
    gates between every pair of qubits. Additionally, a fixed residual skip connection (realized with the identity
    operation) is interleaved between layers to conceptually carry forward the previous layer's state,
    thereby enhancing noise resilience and mitigating information loss.

    The circuit implements the operation:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ U_CZ^(l) · (∏ⱼ₌₁¹⁰ R_(α(l))(π · x_(p_l(j)+10*(l-1))) ) · I_skip^(l-1) ] |0⟩^(⊗10),
    where α(l) = { R_y if l is odd, R_x if l is even }, and p_l(j) is a cyclic permutation defined as
    p_l(j) = (j + (l-1)) mod 10.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Residual Skip Alternating Axis Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this feature map, default is 10.
            n_layers (int): Number of layers. Default is 8 (corresponding to 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input vector is divided into 8 layers of 10 features each. For each layer:
          1. A residual skip connection is applied using the identity operation (for all layers except the first).
          2. A cyclic permutation is applied to the feature-to-qubit assignment. Specifically, for layer l (0-indexed),
             the feature mapped to qubit j is x[ ( (j + l) mod n_qubits ) + 10*l ].
          3. Depending on the layer, an R_y (if layer is odd in 1-indexed terms) or R_x (if layer is even in 1-indexed terms)
             rotation is applied with angle equal to π multiplied by the feature value.
          4. Finally, a full connectivity entanglement layer is applied via controlled-Z (CZ) gates between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each feature is assumed to be in the range [0, 1].
        """
        
        # Loop over layers (0-indexed, where layer 0 corresponds to the 1st layer)
        for layer in range(self.n_layers):
            # Apply residual skip connection from the previous layer (skip for the first layer)
            if layer > 0:
                for qubit in range(self.n_qubits):
                    qml.Identity(wires=[qubit])
            
            # Encode features on the qubits with a cyclic permutation specific to the layer
            for qubit in range(self.n_qubits):
                # Determine permuted feature index: cyclic permutation with offset equal to current layer index
                permuted_index = (qubit + layer) % self.n_qubits
                # Compute the overall feature index in the input vector x
                feature_index = layer * self.n_qubits + permuted_index
                feature_value = x[feature_index]
                angle = np.pi * feature_value
                
                # Alternate rotation axis based on layer: odd layers (1st, 3rd, ...) use RY; even layers use RX
                # Note: layer 0 corresponds to 1st layer (odd) since 0 % 2 == 0
                if layer % 2 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply full connectivity entanglement with controlled-Z gates across all pairs of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
