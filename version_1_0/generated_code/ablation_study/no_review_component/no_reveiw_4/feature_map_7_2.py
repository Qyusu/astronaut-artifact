import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedSingleChannelOverlapReuploadingFeatureMapV4(BaseFeatureMap):
    """
    Streamlined Single-Channel Overlap Reuploading Feature Map - V4
    
    This feature map takes an 80-dimensional PCA-reduced MNIST input and maps it onto a 10-qubit circuit.
    The input is divided into 10 groups of 8 features each. For each qubit (corresponding to a group), the following
    operations are applied:
      1. Primary encoding (U_primary):
         For each feature in the group, apply Rx(2π·x) followed by Rz(2π·x).
      2. A ring entanglement layer (U_ring) using CZ gates connects adjacent qubits in a cyclic manner.
      3. Overlap reuploading (U_overlap):
         For each qubit, reupload overlapping features using Ry(π·x) rotations. The overlapping features consist of
         the last two features of the current group and the first two features of the next group (with cyclic continuity).
      4. A final ring entanglement layer (U_final) is applied using CZ gates between adjacent qubits.
    
    The overall mapping is given by:
      |Φ(x)⟩ = U_final ( ⊗_(i=1)^(10) U_overlap^(i)(x) ) · U_ring ( ⊗_(i=1)^(10) U_primary^(i)(x) ) |0⟩^(⊗10).
    
    Note:
      - The fixed rotation scales ensure a robust linear mapping of data without trainable parameters.
      - This implementation assumes execution on a 10-qubit simulator with an 80-dimensional input vector.
    """
    def __init__(self, n_qubits: int, primary_factor: float = 2 * np.pi, overlap_factor: float = np.pi) -> None:
        """
        Initialize the Streamlined Single-Channel Overlap Reuploading Feature Map - V4.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            primary_factor (float, optional): Scaling factor for primary rotations (Rx and Rz). Defaults to 2π.
            overlap_factor (float, optional): Scaling factor for overlap rotations (Ry). Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # For an 80-dimensional input, we divide into 10 groups of 8 features each.
        self.n_groups: int = 10
        self.group_size: int = 8
        self.primary_factor: float = primary_factor
        self.overlap_factor: float = overlap_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Streamlined Single-Channel Overlap Reuploading Feature Map - V4.

        The circuit operations are performed in the following order:
          1. Primary encoding: For each qubit, corresponding to group i (0-indexed), apply
             Rx(2π · x) and Rz(2π · x) for each of the 8 features in the group.
          2. Apply a ring entanglement layer (U_ring) connecting each qubit with its adjacent qubit cyclically.
          3. Overlap reuploading: For each qubit i, reupload overlapping features by applying Ry(π · x) rotations.
             The overlapping features are taken from:
                - The last two features of group i (indices 8*i+6 and 8*i+7).
                - The first two features of group (i+1) mod 10 (indices 8*((i+1) mod 10) and 8*((i+1) mod 10)+1).
          4. Apply a final ring entanglement layer (U_final) to consolidate the state.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim = self.n_groups * self.group_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_groups * group_size ({expected_dim}).")
        
        # Step 1: Primary encoding for each qubit from its corresponding group
        for qubit in range(self.n_qubits):
            group_start = qubit * self.group_size
            # Apply rotations for each feature in the group
            for j in range(self.group_size):
                feature_index = group_start + j
                # Apply Rx rotation with angle 2π * x[feature_index]
                qml.RX(phi=self.primary_factor * x[feature_index], wires=[qubit])
                # Apply Rz rotation with angle 2π * x[feature_index]
                qml.RZ(phi=self.primary_factor * x[feature_index], wires=[qubit])
        
        # Step 2: First ring entanglement layer (U_ring) connecting adjacent qubits cyclically
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Step 3: Overlap reuploading on each qubit
        for qubit in range(self.n_qubits):
            # Overlap features for qubit i consist of:
            # - The last two features from group i: indices 8*i+6 and 8*i+7
            overlap_indices = [qubit * self.group_size + 6, qubit * self.group_size + 7]
            # - The first two features from group (i+1) mod 10: indices 8*((i+1) mod n_qubits) and 8*((i+1) mod n_qubits)+1
            next_group = (qubit + 1) % self.n_qubits
            overlap_indices.extend([next_group * self.group_size, next_group * self.group_size + 1])
            # Apply Ry rotation for each overlapping feature with angle π * x
            for idx in overlap_indices:
                qml.RY(phi=self.overlap_factor * x[idx], wires=[qubit])
        
        # Step 4: Final ring entanglement layer (U_final) connecting adjacent qubits cyclically
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
