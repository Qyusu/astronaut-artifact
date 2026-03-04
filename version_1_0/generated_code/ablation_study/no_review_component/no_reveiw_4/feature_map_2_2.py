import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappedPartitionedDoubleChannelFeatureMap(BaseFeatureMap):
    """
    Overlapped Partitioned Double-Channel Feature Map
    
    This feature map encodes an 80-dimensional input by assigning an overlapping set
    of features to each qubit. The 80-dimensional input is partitioned into 10 primary
    groups of equal size. For each qubit i, the primary channel uses the features from
    its designated primary group, while the overlapping channel uses the second half of
    its own primary group combined with the first half of the next qubit's primary group
    (with wrap-around for the last qubit). 
    
    The encoding channels are defined as follows:
      U_primary^(i)(x) = ∏(j in P_i)[ R_x(2π * s_primary * x_j) · R_z(2π * s_primary * x_j) ]
      U_overlap^(i)(x) = ∏(j in O_i)[ R_y(π * s_overlap * x_j) ]
    
    After the single-qubit rotations, an entanglement layer is applied which consists of:
      - A CZ gate ring connecting each qubit with its nearest neighbor
      - A set of CNOT gates connecting each qubit with the qubit two positions apart
    
    The fixed scaling factors s_primary and s_overlap can be tuned offline.
    
    Note: The input x is assumed to be an 80-dimensional numpy array with values in [0, 1].
    Although the design does not depend on the number of qubits in principle, this circuit
    is intended to run on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, s_primary: float = 1.0, s_overlap: float = 1.0) -> None:
        """
        Initialize the Overlapped Partitioned Double-Channel Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits=10.
            s_primary (float, optional): Scaling factor for the primary channel rotations. Default is 1.0.
            s_overlap (float, optional): Scaling factor for the overlapping channel rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.s_primary: float = s_primary
        self.s_overlap: float = s_overlap
        
        # Determine the number of features per qubit in the primary partition
        # For an 80-dimensional input, we assume it can be equally divided among qubits.
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")
        self.primary_count: int = 80 // self.n_qubits
        
        # For the overlapping channel, we split the primary group into two halves.
        if self.primary_count % 2 != 0:
            raise ValueError(f"Primary group size ({self.primary_count}) must be even for overlapping split.")
        self.half: int = self.primary_count // 2
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Overlapped Partitioned Double-Channel Feature Map.

        The circuit performs the following steps for each qubit:
          1. Primary channel: Applies a sequence of Rx and Rz rotations for each feature in its primary group
             using angles 2π * s_primary * x_j.
          2. Overlap channel: Applies Ry rotations for each feature in the overlapping set (constructed by
             combining the latter half of its primary group with the first half of the next qubit's primary group)
             using angles π * s_overlap * x_j.
          3. Entanglement: A ring of CZ gates (nearest-neighbor) is applied followed by a set of CNOT gates
             connecting each qubit to the qubit two positions apart.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Check input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Loop over each qubit and apply the encoding gates
        for i in range(self.n_qubits):
            # Determine the primary group for qubit i
            primary_start = i * self.primary_count
            primary_end = primary_start + self.primary_count
            primary_features = x[primary_start:primary_end]
            
            # Primary channel: apply Rx and Rz rotations for each feature in the primary group
            for feature in primary_features:
                angle_rx = 2 * np.pi * self.s_primary * feature
                angle_rz = 2 * np.pi * self.s_primary * feature
                qml.RX(phi=angle_rx, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Overlapping channel: construct overlapping set
            # Take the second half of the current primary group
            overlap_current = primary_features[self.half:]
            
            # Determine the next qubit's primary group (with wrap-around)
            next_qubit = (i + 1) % self.n_qubits
            next_primary_start = next_qubit * self.primary_count
            next_primary_end = next_primary_start + self.half  # take first half
            overlap_next = x[next_primary_start:next_primary_end]
            
            # Concatenate to form the overlapping feature set
            overlapping_features = np.concatenate((overlap_current, overlap_next))
            
            # Apply Ry rotations for each feature in the overlapping set
            for feature in overlapping_features:
                angle_ry = np.pi * self.s_overlap * feature
                qml.RY(phi=angle_ry, wires=[i])
        
        # Entanglement layer
        # 1. Apply a ring of CZ gates connecting each qubit to its nearest neighbor
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, next_qubit])
            
        # 2. Apply CNOT gates connecting each qubit to the qubit two positions apart (second-neighbor coupling)
        for i in range(self.n_qubits):
            target = (i + 2) % self.n_qubits
            qml.CNOT(wires=[i, target])
