import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Double-Permutation Pre-Entanglement Map feature map.

    This feature map embeds an 80-dimensional input vector into a 10-qubit quantum state via 8 sequential layers.
    The 80 features are interpreted as 10 groups of 8 features, where each qubit is assigned 8 features (one per layer).
    For each layer l (0 <= l < 8), the following operations are applied:
      1. Data encoding: For each qubit j, apply a R_y rotation with angle (delta * x[j*8 + l]) and a R_x rotation
         with angle (gamma * x[j*8 + l]). These rotations are fixed and linear functions of the input data.
      2. Early permutation block U_perm^(l): Immediately after the rotations, the qubit indices are permuted. 
         This permutation can be deterministic (a fixed cyclic shift) or randomized (if randomize_perm is True),
         and is implemented as a classical relabeling of the wires via an update of the mapping.
      3. Local entanglement block U_local^(l): A ring of CNOT gates is applied connecting each qubit to its neighbor
         in the current mapping, i.e. CNOT(q_i, q_{(i+1) mod n_qubits}).
      4. Global entanglement block U_corr^(l): CZ gates are applied between qubit pairs as defined by a precomputed
         correlation selection. If a correlation matrix is provided, only qubit pairs (i, j) with correlation greater
         than the threshold tau are coupled; otherwise, all pairs (i < j) are coupled.

    After the first four layers (after layer index 3), a secondary mid-circuit permutation U_perm^(mid) is applied, 
    which deterministically shuffles the qubit assignments (here, by reversing the current mapping) to enhance cross-layer
    feature mixing prior to processing the remaining layers.

    The overall circuit is given by:
      |Φ(x)> = [∏_(l=0)^3 (U_corr^(l) · U_local^(l) · U_perm^(l) · R_l)] · U_perm^(mid) · [∏_(l=4)^7 (U_corr^(l) · U_local^(l) · U_perm^(l) · R_l)] |0>^(⊗10)
    where R_l = ⨂_(j=0)^9 [ R_y(delta*x[j*8+l]) R_x(gamma*x[j*8+l]) ].

    Note:
      - The feature map is designed for a 10-qubit device so that the input vector x must have 80 components.
      - The parameters gamma and delta control the rotation angles for the RX and RY gates, respectively.
      - The threshold tau and the optional correlation matrix allow selection of specific qubit pairs in the global
        entanglement block.
      - The early permutation (applied in every layer) can optionally be randomized via the randomize_perm flag.
    """
    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, tau: float = 0.5, layers: int = 8, randomize_perm: bool = False, corr_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Double-Permutation Pre-Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input and grouping into 10 groups, n_qubits should be 10.
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            tau (float): Threshold for the global entanglement block. Only qubit pairs with correlation > tau are coupled.
            layers (int): Number of re-uploading layers. Defaults to 8.
            randomize_perm (bool): If True, early permutation in each layer is randomized. Defaults to False.
            corr_matrix (Optional[np.ndarray]): A precomputed correlation matrix (shape: n_qubits x n_qubits).
                If provided, only qubit pairs with correlation greater than tau are coupled; otherwise, all pairs (i<j) are used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.tau: float = tau
        self.layers: int = layers
        self.randomize_perm: bool = randomize_perm

        if corr_matrix is None:
            # Default: couple all unique pairs (i,j) with i < j
            self.corr_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
            ]
        else:
            # Build the list of qubit pairs from the correlation matrix that exceed the threshold tau
            self.corr_pairs = []
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    if corr_matrix[i, j] > tau:
                        self.corr_pairs.append((i, j))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Double-Permutation Pre-Entanglement Map.

        The 80-dimensional input vector x is interpreted as 10 groups of 8 features. For each layer l (0 <= l < 8),
        the following operations are applied:
          1. Data encoding: For each qubit j (0 <= j < n_qubits), the feature x[j*8 + l] is encoded via a R_y rotation
             with angle delta * x[j*8 + l] followed by a R_x rotation with angle gamma * x[j*8 + l].
          2. Early permutation block U_perm^(l): The current qubit mapping is updated by either a deterministic cyclic
             shift (if randomize_perm is False) or a randomized permutation (if randomize_perm is True).
          3. Local entanglement block U_local^(l): A ring of CNOT gates is applied on the qubits as per the current mapping.
          4. Global entanglement block U_corr^(l): CZ gates are applied between qubit pairs in self.corr_pairs, using the
             updated mapping.
        After finishing layer 3 (i.e. after the fourth layer), an additional mid-circuit permutation U_perm^(mid) is applied
        to the current mapping (implemented here as a reversal of the mapping).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_features: int = self.n_qubits * self.layers  # For 10 qubits and 8 layers, 80 features are expected
        if x.shape[0] != required_features:
            raise ValueError(f"Expected input of {required_features} features, but got {x.shape[0]}")

        # Initialize mapping: logical qubit indices mapped to physical wires
        current_mapping: List[int] = list(range(self.n_qubits))

        # Loop over each re-uploading layer
        for layer in range(self.layers):
            # Data encoding: Apply R_y and R_x rotations on each qubit using feature from corresponding group
            for qubit in range(self.n_qubits):
                feature_idx: int = qubit * self.layers + layer  # x is arranged as 10 groups of 8 features
                qml.RY(phi=self.delta * x[feature_idx], wires=[current_mapping[qubit]])
                qml.RX(phi=self.gamma * x[feature_idx], wires=[current_mapping[qubit]])
            
            # Early permutation block U_perm^(l): update the mapping
            if self.randomize_perm:
                permuted: List[int] = current_mapping.copy()
                np.random.shuffle(permuted)
                current_mapping = permuted
            else:
                # Deterministic cyclic left shift
                current_mapping = current_mapping[1:] + current_mapping[:1]
            
            # Local entanglement block U_local^(l): apply a ring of CNOT gates
            for i in range(self.n_qubits):
                qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])
            
            # Global entanglement block U_corr^(l): apply CZ gates on selected qubit pairs
            for (i, j) in self.corr_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])
            
            # Apply mid-circuit permutation U_perm^(mid) after the fourth layer (layer index 3)
            if layer == 3:
                # Deterministic mid permutation: reverse the current mapping
                current_mapping = current_mapping[::-1]
