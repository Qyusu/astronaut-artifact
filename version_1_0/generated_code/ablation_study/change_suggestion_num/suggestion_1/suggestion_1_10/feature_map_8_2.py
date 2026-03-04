import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Phase-Augmented Sparse Permutation Cyclic Map feature map class.

    This feature map encodes an 80-dimensional input vector divided into 8 layers, each layer encoding 10 features on 10 qubits.
    In every layer, each qubit undergoes a trio of rotations (RX, RY, and RZ) with rotation angles computed as linear functions
    of the corresponding input feature scaled by factors gamma, delta, and eta respectively.

    For each layer, the following blocks are applied in sequence:
      1. Global entanglement (U_corr): CZ gates are applied between qubit pairs selected from a precomputed correlation matrix
         based on an adaptive threshold tau.
      2. Local entanglement (U_local): A cyclic ring of CZ gates is applied connecting adjacent qubits.
      3. Rotational encoding: Each qubit is rotated with RX, then RY, then RZ using the corresponding input feature.

    After the first 4 layers, a fixed permutation (U_perm) is applied via classical relabeling (implemented here as a reversal
    of the current qubit mapping) before processing the remaining 4 layers. The circuit thus reads:

      |Φ(x)⟩ = (∏_{l=1}^{4}[ U_corr^(l) ⋅ U_local^(l) ⋅ (⊗_{j=1}^{10} RX, RY, RZ) ]) ⋅ U_perm ⋅
                (∏_{l=5}^{8}[ U_corr^(l) ⋅ U_local^(l) ⋅ (⊗_{j=1}^{10} RX, RY, RZ) ]) |0⟩^(⊗10)
    """
    
    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, eta: float = 1.0,
                 tau: float = 0.5, layers: int = 8, corr_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Phase-Augmented Sparse Permutation Cyclic Map feature map.
        
        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            eta (float): Scaling factor for RZ rotations.
            tau (float): Adaptive threshold for the global entanglement block.
            layers (int): Number of encoding layers (default is 8).
            corr_matrix (Optional[np.ndarray]): Precomputed correlation matrix (shape: n_qubits x n_qubits).
                CZ gates are applied between qubit pairs (i, j) if corr_matrix[i, j] > tau. If None, all pairs (i < j) are used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.eta: float = eta
        self.tau: float = tau
        self.layers: int = layers
        
        # Determine global entanglement pairs based on the correlation matrix and threshold.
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
        """Construct the quantum circuit for the Phase-Augmented Sparse Permutation Cyclic Map feature map.
        
        The 80-dimensional input vector x is divided into 8 layers, each with 10 features. For each layer (indexed 0 to 7):
          1. A global entanglement block (U_corr) applies CZ gates between qubit pairs selected via the correlation matrix.
          2. A local entanglement block (U_local) applies a cyclic ring of CZ gates connecting adjacent qubits.
          3. Rotational encoding is performed by applying RX, RY, and RZ (in that order) on each qubit with angles computed as
             gamma * feature, delta * feature, and eta * feature respectively (feature taken from x[layer*10 + j]).
          4. After processing the first 4 layers (i.e. before layer index 4), a fixed permutation (U_perm) is applied by
             reversing the current qubit mapping.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_features: int = self.n_qubits * self.layers
        if x.shape[0] != required_features:
            raise ValueError(f"Expected input with {required_features} features, but got {x.shape[0]}")
        
        # Initialize qubit mapping (logical indices mapped to physical wires)
        current_mapping: List[int] = list(range(self.n_qubits))
        
        for layer in range(self.layers):
            # Apply the fixed permutation U_perm between the first 4 and the last 4 layers
            if layer == 4:
                # Fixed permutation: reverse the current qubit mapping
                current_mapping = current_mapping[::-1]
            
            # Global entanglement block: apply CZ gates from the precomputed correlation pairs
            for (i, j) in self.corr_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])
            
            # Local entanglement block: apply a cyclic ring of CZ gates connecting adjacent qubits
            for i in range(self.n_qubits):
                qml.CZ(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])
            
            # Rotational encoding block: apply RX, then RY, then RZ on each qubit
            for j in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + j  # Map layer and qubit to a feature index in x
                feature_val: float = x[feature_index]
                qml.RX(phi=self.gamma * feature_val, wires=[current_mapping[j]])
                qml.RY(phi=self.delta * feature_val, wires=[current_mapping[j]])
                qml.RZ(phi=self.eta * feature_val, wires=[current_mapping[j]])
