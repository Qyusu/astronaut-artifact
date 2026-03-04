import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformPiFullConnectivityPermutedReuploadingFeatureMap(BaseFeatureMap):
    """Uniform π Full-Connectivity Permuted Reuploading Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 layers of 10 features each.
    For each layer, a fixed permutation function reassigns the 10 features to the 10 qubits to ensure
    balanced encoding. Every qubit undergoes an RY rotation with an angle equal to π times its assigned
    feature. Following the single-qubit rotations, full connectivity entanglement is implemented by applying
    CZ gates between every unique pair of qubits. The CZ gates are applied sequentially to mitigate error
    propagation in noisy devices.

    The encoding for each layer l (l = 1,...,8) is given by:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ (∏_(1 ≤ i < j ≤ 10) CZ(i,j)) ∏ⱼ₌₁¹⁰ R_y(π · xₚ(l,j)) ] |0⟩^(⊗10),
    where for layer l, feature assignment for qubit j is computed as:
        assigned_index = l*10 + p(l)[j]
    with p(l) being a fixed permutation of the indices 0 through 9 for that layer.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, permutation_list: list = None) -> None:
        """Initialize the Uniform π Full-Connectivity Permuted Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10 for this mapping.
            n_layers (int): Number of layers. Default is 8.
            permutation_list (list): Optional list of 8 permutations, each a list of 10 integers representing
                                     the fixed permutation for that layer. If None, a default set is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # If no permutation list is provided, use default fixed permutations for each layer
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
        """Construct the quantum circuit for the Uniform π Full-Connectivity Permuted Reuploading Feature Map.
        
        The input x is an 80-dimensional numpy array. It is partitioned into 8 sequential layers of 10 features each.
        For each layer l (0-indexed), and for each qubit j (0 to 9), the feature is selected based on a fixed permutation:
            assigned_index = l * 10 + permutation_list[l][j]
        An RY rotation with angle π * x[assigned_index] is applied on each qubit.
        After the rotations of each layer, full connectivity entanglement is achieved by applying CZ gates
        between every unique pair of qubits sequentially.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Loop over each layer
        for layer in range(self.n_layers):
            # Apply single-qubit rotations with permuted features for the current layer
            for qubit in range(self.n_qubits):
                # Calculate the assigned feature index: each layer uses 10 features from the input
                permuted_index = self.permutation_list[layer][qubit]
                feature_index = layer * self.n_qubits + permuted_index
                feature_val = x[feature_index]

                # Apply an RY rotation with angle π * feature_val
                qml.RY(phi=np.pi * feature_val, wires=[qubit])

            # Apply full connectivity entanglement: CZ gate between every unique pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
