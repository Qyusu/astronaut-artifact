import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingAxisUniformConnectivityFeatureMap(BaseFeatureMap):
    """Alternating Axis Uniform Connectivity Feature Map.

    This feature map partitions an 80-dimensional input into 8 layers of 10 features each.
    In each layer, a fixed permutation reassigns the features to qubits. For odd-numbered layers (1, 3, 5, 7),
    each qubit undergoes an RY rotation with an angle equal to π times its corresponding feature value.
    In even-numbered layers (2, 4, 6, 8), each qubit is rotated using an RX gate with the same scaling.
    After the rotation stage, full connectivity entanglement is achieved by sequentially applying CZ gates
    between every unique pair of qubits. This design promotes global correlations and enhanced robustness
    in the quantum state encoding.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, permutation_list: list = None) -> None:
        """Initialize the Alternating Axis Uniform Connectivity Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers. Default is 8.
            permutation_list (list): Optional list of 8 permutations, each a list of 10 integers representing
                                     the fixed permutation for that layer. If None, a default set is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Define a default fixed permutation for each layer if none provided
        if permutation_list is None:
            self.permutation_list = [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],         # Layer 1: identity permutation
                [1, 0, 3, 2, 5, 4, 7, 6, 9, 8],         # Layer 2: swap pairs
                [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],         # Layer 3: reverse order
                [2, 5, 1, 8, 6, 9, 0, 7, 3, 4],         # Layer 4: custom permutation
                [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],         # Layer 5: even-odd grouping
                [4, 3, 2, 1, 0, 9, 8, 7, 6, 5],         # Layer 6: reverse split
                [3, 7, 0, 4, 8, 2, 6, 1, 9, 5],         # Layer 7: custom permutation
                [5, 9, 4, 8, 3, 7, 2, 6, 1, 0]          # Layer 8: another custom permutation
            ]
        else:
            self.permutation_list = permutation_list

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Axis Uniform Connectivity Feature Map.
        
        The 80-dimensional input x is partitioned into 8 layers of 10 features each. For each layer l (0-indexed):
          - A fixed permutation is applied to determine the feature assignment for each qubit.
          - If the layer is odd (human count: 1, 3, 5, 7 corresponding to 0-indexed even layers),
            each qubit is rotated using an RY gate with angle π * feature_value.
          - If the layer is even (human count: 2, 4, 6, 8 corresponding to 0-indexed odd layers),
            each qubit is rotated using an RX gate with angle π * feature_value.
          - After the rotations, full connectivity entanglement is applied by sequentially executing CZ gates
            between every unique pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Iterate over each of the 8 layers
        for layer in range(self.n_layers):
            # Apply single-qubit rotations with permuted features for the current layer
            for qubit in range(self.n_qubits):
                # Determine the feature index using the fixed permutation for this layer
                permuted_index = self.permutation_list[layer][qubit]
                feature_index = layer * self.n_qubits + permuted_index
                feature_val = x[feature_index]

                # For odd layers (1-indexed odd, i.e., 0-indexed even), use RY; for even layers use RX
                if layer % 2 == 0:
                    # Odd layer (layer 1, 3, ...): apply RY rotation
                    qml.RY(phi=np.pi * feature_val, wires=[qubit])
                else:
                    # Even layer (layer 2, 4, ...): apply RX rotation
                    qml.RX(phi=np.pi * feature_val, wires=[qubit])

            # Apply full connectivity entanglement by executing CZ gates for every unique pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
