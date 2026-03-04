import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisHybridPermutationWithInterleavedResiduals(BaseFeatureMap):
    """Dual-Axis Hybrid Permutation with Interleaved Residuals Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers
    (each corresponding to 10 features for a 10-qubit system) and applies a fixed, non-trainable
    linear rotation followed by a full connectivity entanglement layer. The rotation axis alternates
    between R_y (for odd layers, when counting in 1-index) and R_x (for even layers), with the rotation
    angle computed as π multiplied by the normalized feature value. A cyclic hybrid permutation strategy
    is employed using a set of four distinct fixed permutations (P1, P2, P3, P4) that repeat across layers
    to diversify feature assignments. An interleaved residual connection, implemented via the
    identity operation, merges the previous quantum state with the current encoding to help preserve
    earlier feature information.

    The circuit implements the operation:
        |Φ(x)⟩ = ∏_{l=1}^{8} [ U_CZ^(l) · (∏_{j=1}^{10} R_{α(l)}(π · x_{q_l(j)+10*(l-1)}) ) · I_res^(l-1) ] |0⟩^(⊗10),
    where α(l) = { R_y if l is odd, R_x if l is even } and q_l(j) follows a cyclic hybrid permutation
    sequence defined via four fixed permutations applied cyclically across layers.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Dual-Axis Hybrid Permutation with Interleaved Residuals Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers. Default is 8 (corresponding to 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Define four distinct fixed permutations for the cyclic hybrid permutation strategy.
        # P1: Identity permutation
        p1 = list(range(self.n_qubits))
        # P2: Reverse permutation
        p2 = list(reversed(range(self.n_qubits)))
        # P3: Cyclic shift by 1
        p3 = [(i + 1) % self.n_qubits for i in range(self.n_qubits)]
        # P4: Cyclic shift by 2
        p4 = [(i + 2) % self.n_qubits for i in range(self.n_qubits)]

        # The permutation sequence will cycle through P1, P2, P3, and P4
        self.permutations = [p1, p2, p3, p4]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis Hybrid Permutation with Interleaved Residuals Feature Map.

        The 80-dimensional input vector is divided into 8 layers of 10 features each. For each layer:
          1. If not the first layer, apply an identity operation on each qubit as an interleaved residual
             connection to merge the quantum state from previous layers.
          2. Select a fixed permutation from a cyclic sequence (P1, P2, P3, P4) to remap the 10 features
             to the 10 qubits. The feature for qubit j in layer l is taken from x[layer*10 + permutation[j]].
          3. Apply a rotation gate with an angle equal to π times the feature value. Odd layers
             (1st, 3rd, ...) use R_y rotations and even layers (2nd, 4th, ...) use R_x rotations.
          4. Execute a full connectivity entanglement layer by applying controlled-Z (CZ) gates between every
             pair of qubits to foster global correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each value is in the range [0, 1].
        """
        
        # Loop over each layer (0-indexed; layer 0 corresponds to the 1st layer)
        for layer in range(self.n_layers):
            # Apply interleaved residual connection (identity operation) from the previous layer, if any.
            if layer > 0:
                for qubit in range(self.n_qubits):
                    qml.Identity(wires=[qubit])
            
            # Select the permutation for this layer from the cyclic sequence
            permutation = self.permutations[layer % len(self.permutations)]
            
            # Encode features on each qubit using the selected permutation
            for qubit in range(self.n_qubits):
                # Calculate the index in the input x using the fixed permutation
                # The feature index is given by: layer * n_qubits + permutation[qubit]
                feature_index = layer * self.n_qubits + permutation[qubit]
                feature_value = x[feature_index]
                angle = np.pi * feature_value
                
                # For odd layers (in 1-indexing, i.e., layer 0, 2, 4, ... in 0-indexing) use R_y; even layers use R_x
                if layer % 2 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply full connectivity entanglement using controlled-Z (CZ) gates between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
