import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Sparse Dual-Permutation Cyclic Map feature map.

    This feature map encodes an 80-dimensional input vector (obtained via PCA) into a 10-qubit quantum state
    through 8 sequential layers. In each layer the 10 features (one per qubit) are encoded via fixed RY and RX
    rotations with scaling factors delta and gamma. In layers 1 and 2 an early permutation block is applied
    (via a deterministic cyclic shift) immediately after the rotation stage to reassign the qubit indices.
    After the rotation (and early permutation, when applicable), a local entanglement block is implemented by
    applying a ring of CZ gates connecting adjacent qubits (according to the current mapping). For layers 3 to 8,
    a global entanglement block is further incorporated by applying additional CZ gates between qubit pairs
    selected from a precomputed correlation matrix (using a threshold tau).
    Moreover, between layers 4 and 5 a mid-circuit permutation block (implemented as a reversal of the qubit mapping)
    is employed to enhance cross-layer feature interactions. 

    The overall circuit is structured as follows (using 1-indexed layer notation):
      |Φ(x)> = [∏_{l=1}^{2} (U_local^(l) ⋅ U_early^(l) ⋅ R_l)] ⋅ U_perm^(mid) ⋅ [∏_{l=3}^{8} (U_corr^(l) ⋅ U_local^(l) ⋅ R_l)] |0>^{\otimes 10}
    where for each layer l (with l = 1,...,8):
      R_l   = ⨂_{j=1}^{10} [ R_y(delta * x_{10(l-1)+j})  R_x(gamma * x_{10(l-1)+j}) ]
      U_early^(l) is applied only in layers 1 and 2 via a fixed cyclic permutation,
      U_local^(l)  = ring of CZ gates connecting adjacent qubits,
      U_corr^(l)   = CZ gates applied on qubit pairs selected from a correlation matrix (for l ≥ 3), and
      U_perm^(mid) is applied between layers 4 and 5 as a deterministic reversal of the current qubit mapping.

    Note:
      - The input vector x must have 80 components (8 layers × 10 qubits per layer).
      - The design is hardware-aware and relies on classical relabeling (permutation blocks) to minimize circuit depth.
    """
    
    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, tau: float = 0.5, layers: int = 8, corr_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Enhanced Sparse Dual-Permutation Cyclic Map feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input segmented into 8 layers, n_qubits should be 10.
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            tau (float): Threshold for including qubit pairs in the global entanglement block.
            layers (int): Number of layers. Defaults to 8.
            corr_matrix (Optional[np.ndarray]): Precomputed correlation matrix (shape: n_qubits x n_qubits).
                If provided, only qubit pairs with correlation greater than tau are coupled; otherwise, all pairs (i < j) are used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.tau: float = tau
        self.layers: int = layers
        
        # Determine qubit coupling pairs for the global entanglement block using the correlation matrix
        if corr_matrix is None:
            # Default: use all unique pairs (i < j)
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
        """Construct the quantum circuit for the Enhanced Sparse Dual-Permutation Cyclic Map feature map.
        
        The input x (of shape (80,)) is segmented into 8 layers of 10 features each. For each layer:
          1. For each qubit j, apply a R_y rotation with angle (delta * x[10*l + j]) followed by a R_x rotation with angle (gamma * x[10*l + j]).
          2. In layers 1 and 2 (i.e. layer indices 0 and 1), perform an early permutation block by cyclically shifting the qubit mapping.
          3. Apply a local entanglement block using a ring of CZ gates connecting adjacent qubits (according to the current mapping).
          4. In layers 3 to 8 (layer indices 2 and above), additionally apply a global entanglement block by coupling qubit pairs from a
             precomputed correlation list (self.corr_pairs).
          5. Between layers 4 and 5 (after completing layer index 3), apply a mid-circuit permutation block by reversing the current mapping.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_features: int = self.n_qubits * self.layers  # Expected number of features is 10 * 8 = 80
        if x.shape[0] != required_features:
            raise ValueError(f"Expected input of {required_features} features, but got {x.shape[0]}")
        
        # Initialize the qubit mapping: logical indices mapped to physical wires
        current_mapping: List[int] = list(range(self.n_qubits))
        
        for layer in range(self.layers):
            # For each layer, assign 10 features: one per qubit
            for qubit in range(self.n_qubits):
                feature_idx: int = layer * self.n_qubits + qubit  # x is segmented into 8 groups of 10 features
                # Data encoding: apply R_y then R_x rotations on the qubit determined by the current mapping
                qml.RY(phi=self.delta * x[feature_idx], wires=[current_mapping[qubit]])
                qml.RX(phi=self.gamma * x[feature_idx], wires=[current_mapping[qubit]])
            
            # Early permutation block: applied only in layers 1 and 2 (layer indices 0 and 1)
            if layer in [0, 1]:
                # Deterministic cyclic permutation (left shift by one)
                current_mapping = current_mapping[1:] + current_mapping[:1]
            
            # Local entanglement block: apply a ring of CZ gates connecting adjacent qubits
            for i in range(self.n_qubits):
                qml.CZ(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])
            
            # Global entanglement block: applied in layers 3 to 8 (layer indices >= 2)
            if layer >= 2:
                for (i, j) in self.corr_pairs:
                    qml.CZ(wires=[current_mapping[i], current_mapping[j]])
            
            # Mid-circuit permutation block: applied between layers 4 and 5 (after completing layer index 3)
            if layer == 3:
                # Deterministic permutation: reverse the current qubit mapping
                current_mapping = current_mapping[::-1]
