import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappedPartitionedEnhancedDualChannelFeatureMapV2(BaseFeatureMap):
    """
    Overlapped Partitioned & Enhanced Dual-Channel Feature Map - V2
    
    This feature map encodes an 80-dimensional input vector by dividing it into 10 primary groups of 8 features.
    Each qubit is assigned a primary channel and an overlapping channel. In the primary channel, the features
    from the corresponding group are encoded via sequential Rx(2π·x) and Rz(2π·x) rotations. In the overlapping
    channel, each qubit is enriched with 4 features: the last 2 features of the previous group (with cyclic wrapping)
    and the first 2 features of its own group, encoded using Ry(π·x) rotations. 
    
    Following the encoding, an entanglement layer is applied in two phases: a CZ-based ring forms nearest-neighbor
    coupling in a cyclic pattern, and supplementary CNOT gates establish next-nearest neighbor entanglement to
    capture extended correlations.
    
    Note:
        - This circuit is designed specifically for a 10-qubit system (80 features divided into 10 groups).
        - If n_qubits != 10, this implementation will raise an error.
    """

    def __init__(self, n_qubits: int) -> None:
        """
        Initialize the Overlapped Partitioned & Enhanced Dual-Channel Feature Map - V2.
        
        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10 qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        if self.n_qubits != 10:
            raise ValueError(f"Overlapped Partitioned & Enhanced Dual-Channel Feature Map - V2 requires 10 qubits, but got {self.n_qubits}.")
        
        # Primary group size is fixed at 8 features per qubit
        self.primary_group_size: int = 8
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Overlapped Partitioned & Enhanced Dual-Channel Feature Map - V2.
        
        The circuit performs the following steps:
          1. Divide the 80-dimensional input x into 10 primary groups of 8 features each.
          2. For each qubit i (corresponding to primary group i):
             a. Primary channel encoding:
                For each feature in group i, apply:
                  - Rx(2π * x_feature) followed by Rz(2π * x_feature) on qubit i.
             b. Overlapping channel encoding:
                Apply Ry(π * x_feature) using the last 2 features from the previous group (cyclic) and the
                first 2 features from the current group.
          3. Entanglement layer:
             a. Apply a cyclic ring of CZ gates between each qubit and its nearest neighbor.
             b. Apply CNOT gates between each qubit and its next-nearest neighbor (cyclic) to enhance coupling.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each qubit (10 qubits assumed)
        for i in range(self.n_qubits):
            # Primary channel: use features from group i (indices i*8 to i*8+7)
            start_primary = i * self.primary_group_size
            end_primary = start_primary + self.primary_group_size
            for feature_index in range(start_primary, end_primary):
                # Apply Rx rotation with angle 2π * x[feature_index]
                qml.RX(phi=2 * np.pi * x[feature_index], wires=[i])
                # Apply Rz rotation with angle 2π * x[feature_index]
                qml.RZ(phi=2 * np.pi * x[feature_index], wires=[i])
            
            # Overlapping channel:
            # Determine previous group index with cyclic wrapping
            prev_group = (i - 1) % self.n_qubits
            # Last 2 features from the previous group
            last_two_prev_start = prev_group * self.primary_group_size + self.primary_group_size - 2
            last_two_prev_indices = [last_two_prev_start, last_two_prev_start + 1]
            
            # First 2 features from the current group
            first_two_current = [i * self.primary_group_size, i * self.primary_group_size + 1]
            
            # Combined overlapping indices (4 features in total)
            overlap_indices = last_two_prev_indices + first_two_current
            for idx in overlap_indices:
                qml.RY(phi=np.pi * x[idx], wires=[i])
        
        # Entanglement layer:
        # Phase 1: CZ-based cyclic ring (nearest-neighbor entanglement)
        for i in range(self.n_qubits):
            next_neigh = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, next_neigh])
        
        # Phase 2: CNOT-based next-nearest neighbor entanglement (cyclic)
        for i in range(self.n_qubits):
            next_next = (i + 2) % self.n_qubits
            qml.CNOT(wires=[i, next_next])
