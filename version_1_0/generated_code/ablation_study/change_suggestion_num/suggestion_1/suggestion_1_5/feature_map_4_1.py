import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Selective Pairing RY Feature Map

    This feature map encodes an 80-dimensional input (PCA-reduced) by splitting it into 8 ordered groups of 10 features.
    In each group, each feature is encoded via an RY rotation with angle π * x, followed by a cyclic (ring-based) entanglement
    using controlled-Z (CZ) gates to reinforce intra-group correlations. In a subsequent selective inter-group entanglement
    layer, adjacent groups with high Pearson correlation (computed from the classical features) are further entangled by an
    additional layer of CZ gates (using a different pairing pattern) to capture crucial global structure without over-entangling.

    Note: Although the design is in principle independent of the number of qubits, this implementation is generated for
    a 10-qubit simulator. 

    Hyperparameters:
      - n_qubits (int): Number of qubits (expected to be 10).
      - blocks (int): Number of groups to split the input features into (default: 8, for 80 features).
      - features_per_block (int): Number of features per group (default: 10).
      - pairing_threshold (float): Threshold for the absolute Pearson correlation between adjacent groups
                                   to decide whether to apply inter-group entanglement (default: 0.5).
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, pairing_threshold: float = 0.5) -> None:
        """
        Initialize the Selective Pairing RY Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this implementation, typically 10.
            blocks (int, optional): Number of groups to partition the input features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
            pairing_threshold (float, optional): Correlation threshold to decide inter-group entanglement. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.pairing_threshold: float = pairing_threshold

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Selective Pairing RY Feature Map.

        The input 80-dimensional vector is divided into 8 groups of 10 features each. For each group:
          1. Each feature is encoded with an RY rotation on a corresponding qubit, with rotation angle π * feature_value.
          2. A cyclic (ring-based) intra-group entanglement is implemented using CZ gates between neighboring qubits (with
             periodic boundary conditions).

        Between adjacent groups, a selective inter-group entanglement layer is applied based on the Pearson correlation
        computed between the two groups. If the absolute correlation exceeds a predefined threshold, an extra layer of
        CZ gates is applied (using a next-nearest neighbor pairing pattern) to couple the groups.

        Args:
            x (np.ndarray): Input feature vector (expected shape (80,)).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be {expected_dim}-dimensional.")

        # Process each group sequentially
        for g in range(self.blocks):
            start_idx: int = g * self.features_per_block
            # Apply local RY rotations for the current group
            for i in range(self.features_per_block):
                angle: float = np.pi * x[start_idx + i]
                qml.RY(phi=angle, wires=[i])
            
            # Apply intra-group cyclic (ring) entanglement using CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])
            
            # If not the last group, decide on selective inter-group entanglement
            if g < self.blocks - 1:
                # Extract current and next group features
                group_current: np.ndarray = x[start_idx : start_idx + self.features_per_block]
                group_next: np.ndarray = x[start_idx + self.features_per_block : start_idx + 2 * self.features_per_block]
                # Compute Pearson correlation between the two groups
                corr_matrix: np.ndarray = np.corrcoef(group_current, group_next)
                pearson_corr: float = corr_matrix[0, 1]
                
                # Apply inter-group entanglement only if the absolute correlation exceeds the threshold
                if abs(pearson_corr) >= self.pairing_threshold:
                    # Use an alternative pairing: next-nearest neighbor (offset = 2) to differentiate from intra-group entanglement
                    for i in range(self.n_qubits):
                        target: int = (i + 2) % self.n_qubits
                        qml.CZ(wires=[i, target])
        
        # End of feature map
        return
