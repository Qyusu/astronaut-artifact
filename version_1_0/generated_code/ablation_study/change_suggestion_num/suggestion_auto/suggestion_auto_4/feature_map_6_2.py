import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformInterleavedFullConnectivityFeatureMap(BaseFeatureMap):
    """Uniform Interleaved Full-Connectivity Feature Map.
    
    This feature map divides the 80 PCA-reduced features into 8 layers. Each layer maps 10 features to 10 qubits using
    a fixed, optimized permutation ensuring a consistent feature-to-qubit assignment across all layers. In every layer,
    each qubit undergoes an R_y rotation with an angle equal to π multiplied by its corresponding feature value. 
    After the encoding in each layer, a full connectivity entanglement is applied by executing controlled-Z (CZ) gates
    between every pair of qubits in one consolidated step, thereby establishing robust global correlations.
    
    The circuit implements the following operation:
    
    |Φ(x)> = ∏_(l=1)^8 [ (∏_(1 ≤ i < j ≤ 10) CZ(i,j)) · (∏_(j=1)^10 R_y(π · x_[p(j) + 10*(l-1)])) ] |0>^(⊗10)
    
    where p(j) is a single fixed optimized permutation used for all layers.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, permutation: list = None) -> None:
        """Initialize the Uniform Interleaved Full-Connectivity Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (re-uploadings). Default is 8 (corresponding to 80 features).
            permutation (list): Fixed optimized permutation for feature-to-qubit mapping. If not provided, a default
                                permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Set a default fixed permutation if none is provided (an optimized mapping can be supplied)
        if permutation is None:
            self.permutation = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input 80-dimensional vector (obtained via PCA) is divided into 8 layers. In each layer, the feature-to-qubit
        mapping is determined by a fixed permutation. Each qubit is then rotated about the Y-axis by an angle equal to
        π multiplied by the corresponding feature value. After the rotations in each layer, full connectivity entanglement
        is applied by executing controlled-Z (CZ) gates between every pair of qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each value is assumed to lie in the range [0, 1].
        """
        # Iterate over each layer in the circuit
        for layer in range(self.n_layers):
            # Apply R_y rotations based on the permuted feature assignment
            for qubit in range(self.n_qubits):
                # Compute the index in the 80-dimensional input x using the fixed permutation
                feature_index = self.permutation[qubit] + layer * self.n_qubits
                feature_value = x[feature_index]
                angle = np.pi * feature_value
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply full connectivity entanglement by executing CZ gates between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
