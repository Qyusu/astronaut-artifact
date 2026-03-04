import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Dual-Threshold Entanglement Map feature map class.

    This feature map encodes an 80-dimensional input vector by partitioning the data into 10 groups (each of 8 features) and
    re-uploading them over 8 layers. In each layer, each qubit undergoes fixed RX, RY, and RZ rotations with rotation angles
    computed linearly from the corresponding input feature. Immediately after the rotation stage, an early deterministic
    permutation block (U_perm^(l)) is applied via classical relabeling to mix qubit indices. Then, a local entanglement block
    is applied as a ring of CNOT gates across adjacent qubits. Finally, a hierarchical global entanglement block is applied,
    split into two sub-blocks: U_moderate (using CZ gates on qubit pairs with moderate correlations based on a lower threshold
    tau_low) and U_strong (using CZ gates on pairs with strong correlations based on a high threshold tau_high).
    An additional mid-circuit permutation (U_perm^(mid)) is applied between layers 4 and 5 to further remix qubit ordering.

    The overall circuit for layer l is constructed as:
      U_strong^(l) · U_moderate^(l) · U_local^(l) · U_perm^(l) · ( ⨂_{j=1}^{10} [RZ(η*x), RY(δ*x), RX(γ*x)] )
    with a mid-layer permutation inserted between layers 4 and 5.
    """

    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, eta: float = 1.0,
                 tau_high: float = 0.7, tau_low: float = 0.4, layers: int = 8,
                 corr_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Hierarchical Dual-Threshold Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the 80-dimensional input).
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            eta (float): Scaling factor for RZ rotations.
            tau_high (float): High threshold for strong correlations (for U_strong).
            tau_low (float): Low threshold for moderate correlations (for U_moderate).
            layers (int): Number of re-uploading layers (default 8).
            corr_matrix (Optional[np.ndarray]): Precomputed correlation matrix (shape: n_qubits x n_qubits) for qubit correlations.
                For each pair (i, j) with i < j, if corr_matrix[i, j] >= tau_high the pair is added to strong correlations, 
                whereas if tau_low <= corr_matrix[i, j] < tau_high it is added to moderate correlations. 
                If None, defaults to all pairs being strongly correlated and moderate block is empty.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.eta: float = eta
        self.tau_high: float = tau_high
        self.tau_low: float = tau_low
        self.layers: int = layers

        # Precompute the sets of qubit pairs for strong and moderate global entanglement
        if corr_matrix is None:
            # If no correlation matrix is provided, assume all pairs are strongly correlated
            self.strong_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
            ]
            self.moderate_pairs: List[Tuple[int, int]] = []
        else:
            self.strong_pairs = []
            self.moderate_pairs = []
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    if corr_matrix[i, j] >= tau_high:
                        self.strong_pairs.append((i, j))
                    elif corr_matrix[i, j] >= tau_low:
                        self.moderate_pairs.append((i, j))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Dual-Threshold Entanglement Map feature map.

        The 80-dimensional input vector x is partitioned into 10 groups (each of 8 features) and re-uploaded over 8 layers.
        For each layer (l = 0,...,7):
          1. Rotational encoding: For each qubit j (j = 0,..., n_qubits-1), apply RX, RY, and RZ rotations with angles computed as
             gamma * feature, delta * feature, and eta * feature respectively. The feature used is x[8*j + l].
          2. Early permutation block (U_perm^(l)): A fixed classical relabeling (implemented as a cyclic shift) is applied to the
             current qubit mapping.
          3. Local entanglement block (U_local^(l)): A ring of CNOT gates is applied connecting adjacent qubits in the current mapping.
          4. Global entanglement blocks:
             - U_moderate^(l): Apply CZ gates on qubit pairs from the moderate correlation set.
             - U_strong^(l): Apply CZ gates on qubit pairs from the strong correlation set.
          5. A mid-circuit permutation (U_perm^(mid)) is applied after layer 4 (i.e., after processing the 4th layer) via classical relabeling
             (implemented here as a reversal of the current qubit mapping) to enhance cross-layer mixing.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features: int = self.n_qubits * 8  # 10 qubits * 8 layers = 80 features
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input with {expected_features} features, but got {x.shape[0]}")

        # Initialize the current mapping from logical qubits to physical wires
        current_mapping: List[int] = list(range(self.n_qubits))

        for layer in range(self.layers):
            # Rotation stage: For each qubit j, apply RX, RY, and RZ rotations based on the feature value.
            for j in range(self.n_qubits):
                feature_index: int = 8 * j + layer  # Maps to a unique feature in the 80-dimensional input
                feature_val: float = x[feature_index]
                qml.RX(phi=self.gamma * feature_val, wires=[current_mapping[j]])
                qml.RY(phi=self.delta * feature_val, wires=[current_mapping[j]])
                qml.RZ(phi=self.eta * feature_val, wires=[current_mapping[j]])

            # Early deterministic permutation block U_perm^(l): perform a cyclic shift of the current mapping
            # (e.g., shift left by one position) to promote diverse interactions.
            current_mapping = current_mapping[1:] + current_mapping[:1]

            # Local entanglement block U_local^(l): apply a ring of CNOT gates between adjacent qubits
            for i in range(self.n_qubits):
                qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])

            # Global entanglement blocks:
            # First, apply moderate entanglement (U_moderate^(l)) with CZ gates for qubit pairs in the moderate set
            for (i, j) in self.moderate_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])
            # Next, apply strong entanglement (U_strong^(l)) with CZ gates for qubit pairs in the strong set
            for (i, j) in self.strong_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])

            # Mid-circuit permutation U_perm^(mid): after the 4th layer (i.e., layer index 3) apply a fixed permutation
            if layer == 3:
                # For this mid-layer permutation, reverse the current mapping
                current_mapping = current_mapping[::-1]
