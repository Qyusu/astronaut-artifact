import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedDynamicPermutationFullConnectivityFeatureMap(BaseFeatureMap):
    """Interleaved Dynamic Permutation Full Connectivity Feature Map.
    
    This feature map divides the 80 input features into 8 layers, each mapping to a 10-qubit system. In every layer,
    each qubit undergoes an R_y rotation with an angle equal to π multiplied by its corresponding feature value. The
    feature-to-qubit mapping is determined by a hybrid permutation strategy: for odd layers the primary fixed permutation P
    is used, while for even layers a cyclically shifted secondary permutation Q is employed. Immediately after the
    encoding in each layer, a full connectivity entanglement is applied via CZ gates arranged in a staggered sequential
    sub-layer approach to capture both intra-layer and inter-layer correlations.

    Formula:
    |Φ(x)> = ∏(l=1 to 8) [ U_CZ^(l) ∏(j=1 to 10) R_y(π * x_{p(l,j)}) ] |0>^(⊗10),
    where p(l,j) = P(j) if l is odd and Q(j) if l is even, with Q derived as a cyclic shift of P.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, primary_permutation: list = None) -> None:
        """Initialize the Interleaved Dynamic Permutation Full Connectivity Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of reuploading layers. Default is 8 (corresponding to 80 features).
            primary_permutation (list): Primary fixed permutation for feature assignment. If not provided, a default permutation
                                        is used. Even layers will use a cyclic shift of this permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Set a default primary permutation if none is provided
        if primary_permutation is None:
            self.primary_permutation = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
        else:
            self.primary_permutation = primary_permutation

        # Derive the secondary permutation as a cyclic shift (by one position) of the primary permutation
        self.secondary_permutation = self.primary_permutation[1:] + self.primary_permutation[:1]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The 80-dimensional input vector is divided into 8 layers. In each layer, the feature assignment to qubits
        is determined dynamically: layers with even index (i.e., layer 1, 3, 5, 7 in human counting) use the primary
        permutation, while layers with odd index (i.e., layer 2, 4, 6, 8) use the cyclically shifted secondary permutation.
        After applying an R_y rotation on each qubit with an angle given by π * feature_value, a full connectivity
        entanglement is applied using CZ gates. The CZ gates are arranged in two staggered sub-layers: one applies
        CZ operations for qubit pairs where (i+j) is even, and the other for pairs where (i+j) is odd.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each value is assumed to lie in the range [0, 1].
        """
        for layer in range(self.n_layers):
            # Determine the current permutation based on the layer index
            # Using 0-indexing: even layer indices correspond to odd-numbered layers (use primary permutation),
            # odd layer indices correspond to even-numbered layers (use secondary permutation).
            current_perm = self.primary_permutation if (layer % 2 == 0) else self.secondary_permutation
            
            # Apply the R_y rotations for this layer
            for qubit in range(self.n_qubits):
                # Compute the feature index: each layer uses a distinct block of 10 features and the permutation orders them
                feature_index = current_perm[qubit] + layer * self.n_qubits
                feature_value = x[feature_index]
                angle = np.pi * feature_value
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply full connectivity entanglement via CZ gates in a staggered sequential sub-layer approach
            # First sub-layer: Apply CZ gates for pairs where (i + j) is even
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    if (i + j) % 2 == 0:
                        qml.CZ(wires=[i, j])
            
            # Second sub-layer: Apply CZ gates for pairs where (i + j) is odd
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    if (i + j) % 2 == 1:
                        qml.CZ(wires=[i, j])
