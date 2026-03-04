import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Triple-Rotation Enhanced Double Permutation Map feature map.
    
    In this feature map, the 80-dimensional input vector is first divided into 10 groups of 8 features.
    Across 8 re-uploading layers, each qubit undergoes a fixed sequence of rotations: a RZ rotation (encoding phase
    information), followed by a RY rotation (introducing state mixing), and finally a RX rotation (capturing amplitude information).
    Each rotation angle is computed as a linear function of the corresponding input feature, scaled by fixed factors
    (eta for RZ, delta for RY, and gamma for RX). Immediately after the rotation block in each layer, a deterministic
    early permutation is applied via classical relabeling (implemented as a cyclic left shift) to promote diverse inter-qubit interactions.
    A secondary, mid-circuit permutation (implemented as a reversal of the qubit ordering) is executed between the 4th and 5th layers.
    Local entanglement is established using a ring of CNOT gates connecting adjacent qubits, while a global entanglement block
    applies CZ gates between qubit pairs selected from a precomputed correlation set (with correlations exceeding an adaptive
    threshold tau).
    
    The overall circuit structure is given by:
      |Φ(x)> = (∏_{l=1}^{4} [ U_corr^(l) ⋅ U_local^(l) ⋅ U_perm^(l) ⋅ (⊗_{j=1}^{10} Rz(eta*x_{8*(j-1)+l}) R_y(delta*x_{8*(j-1)+l}) R_x(gamma*x_{8*(j-1)+l}) ] )
                ⋅ U_perm^(mid) ⋅ (∏_{l=5}^{8} [ U_corr^(l) ⋅ U_local^(l) ⋅ U_perm^(l) ⋅ (⊗_{j=1}^{10} Rz(eta*x_{8*(j-1)+l}) R_y(delta*x_{8*(j-1)+l}) R_x(gamma*x_{8*(j-1)+l}) ] ) |0>^(⊗10)
    
    Note:
      - The input vector x must have n_qubits * 8 elements (for 10 qubits, 80 features are required).
      - The early permutation is applied in every layer, while the mid-circuit permutation is applied once after the 4th layer.
    """
    
    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, eta: float = 1.0, tau: float = 0.5, layers: int = 8, corr_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Triple-Rotation Enhanced Double Permutation Map feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            eta (float): Scaling factor for RZ rotations.
            tau (float): Adaptive threshold for global entanglement (CZ gates).
            layers (int): Number of re-uploading layers (default is 8).
            corr_matrix (Optional[np.ndarray]): Precomputed correlation matrix (shape: n_qubits x n_qubits).
                If provided, only qubit pairs with correlation greater than tau are coupled; otherwise, all pairs (i < j) are used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.eta: float = eta
        self.tau: float = tau
        self.layers: int = layers
        
        if corr_matrix is None:
            self.corr_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
            ]
        else:
            self.corr_pairs = []
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    if corr_matrix[i, j] > tau:
                        self.corr_pairs.append((i, j))
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Triple-Rotation Enhanced Double Permutation Map feature map.
        
        The 80-dimensional input vector x is divided into 10 groups of 8 features. For each of the 8 re-uploading layers:
          1. Each qubit (associated with a fixed group) undergoes three rotations in sequence:
             RZ(phi = eta * feature), RY(phi = delta * feature), and RX(phi = gamma * feature),
             where the feature is selected as x[8*j + layer] for the j-th qubit group.
          2. An early permutation block (cyclic left shift) is applied via classical relabeling to reassign qubit ordering.
          3. A local entanglement block is implemented using a ring of CNOT gates connecting adjacent qubits in the current mapping.
          4. A global entanglement block applies CZ gates between qubit pairs from a precomputed correlation set.
          5. After the 4th layer (i.e., after layer index 3), a mid-circuit permutation (reversal of the qubit ordering) is performed.
        
        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For 10 qubits, this should be (80,).
        """
        required_features: int = self.n_qubits * 8
        if x.shape[0] != required_features:
            raise ValueError(f"Expected input of {required_features} features, but got {x.shape[0]}")
        
        # Initialize qubit mapping: logical qubit indices mapped to physical wires
        current_mapping: List[int] = list(range(self.n_qubits))
        
        for layer in range(self.layers):
            # Triple rotation block: for each qubit group j, use the corresponding feature x[8*j + layer]
            for j in range(self.n_qubits):
                feature_index: int = 8 * j + layer  # each group of 8 features corresponds to a qubit
                feature_val: float = x[feature_index]
                qml.RZ(phi=self.eta * feature_val, wires=[current_mapping[j]])
                qml.RY(phi=self.delta * feature_val, wires=[current_mapping[j]])
                qml.RX(phi=self.gamma * feature_val, wires=[current_mapping[j]])
            
            # Early permutation block: apply a cyclic left shift to the current qubit mapping
            current_mapping = current_mapping[1:] + current_mapping[:1]
            
            # Local entanglement block: apply a ring of CNOT gates connecting adjacent qubits
            for i in range(self.n_qubits):
                qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])
            
            # Global entanglement block: apply CZ gates between qubit pairs with sufficient correlation
            for (i, j) in self.corr_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])
            
            # Mid-circuit permutation: after the 4th layer (layer index 3), reverse the qubit ordering
            if layer == 3:
                current_mapping = current_mapping[::-1]
