import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BidirectionalIntegratedOverlapReuploadingFeatureMapV6(BaseFeatureMap):
    """
    Bidirectional Integrated Overlap Reuploading Feature Map - V6

    This feature map implements the following steps on a 10-qubit system (assuming an 80-dimensional input):
      1. U_primary: The 80-dimensional input is segmented into 10 groups of 8 features each. On each qubit i,
         the features of group i are encoded via a sequence of Rx and Rz rotations with angles 2π·x.
         That is, for each feature in the group, apply:
             RX(2π · x) followed by RZ(2π · x).

      2. U_ring: A cyclic ring entanglement layer is applied by performing CZ gates between each qubit
         and its adjacent neighbor in a cyclic manner.

      3. U_overlap: For each qubit i, an overlap encoding is performed using boundary features:
         the last two features of group i and the first two features of group (i+1 mod 10) are reuploaded
         using two parallel channels:
             - Forward channel: apply RY(π · x) rotations
             - Reverse channel: apply RZ(π · x) rotations
         In the circuit, these channels are applied sequentially on the same qubit with the RY rotations
         first followed by the RZ rotations.

      4. U_fusion: An inter-channel fusion entanglement layer is applied to merge the bidirectional
         information. Here, we simulate the fusion by entangling qubits in two halves of the register. For
         a 10-qubit system, we apply CZ between qubit i and qubit (i+5) for i = 0,...,4.

      5. U_global: Finally, a global entanglement layer is applied by executing CZ gates between every unique
         pair of qubits.

    The overall circuit is given by:
      |Φ(x)⟩ = U_global · U_fusion · (⊗₍i=1₎¹⁰ U_overlap^(i)(x)) · U_ring · (⊗₍i=1₎¹⁰ U_primary^(i)(x)) |0⟩^(⊗10)

    Note: The input vector x must be an 80-dimensional NumPy array with values normalized in [0, 1].
    """
    def __init__(self, n_qubits: int, 
                 primary_rx_factor: float = 2 * np.pi, 
                 primary_rz_factor: float = 2 * np.pi, 
                 overlap_ry_factor: float = np.pi, 
                 overlap_rz_factor: float = np.pi) -> None:
        """
        Initialize the Bidirectional Integrated Overlap Reuploading Feature Map - V6.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input partitioned into groups of 8, n_qubits should be 10.
            primary_rx_factor (float, optional): Scaling factor for RX rotations in the primary encoding. Defaults to 2π.
            primary_rz_factor (float, optional): Scaling factor for RZ rotations in the primary encoding. Defaults to 2π.
            overlap_ry_factor (float, optional): Scaling factor for RY rotations in the overlap encoding. Defaults to π.
            overlap_rz_factor (float, optional): Scaling factor for RZ rotations in the overlap encoding. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # For an 80-dimensional input segmented into groups of 8 features
        self.group_size: int = 8
        
        # Scaling factors for primary encoding (U_primary)
        self.primary_rx_factor: float = primary_rx_factor
        self.primary_rz_factor: float = primary_rz_factor
        
        # Scaling factors for overlap encoding (U_overlap)
        self.overlap_ry_factor: float = overlap_ry_factor
        self.overlap_rz_factor: float = overlap_rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Bidirectional Integrated Overlap Reuploading Feature Map - V6.

        The circuit applies the following sequence:
          1. Primary encoding (U_primary): Each qubit encodes its assigned group of 8 features using RX and RZ rotations.
          2. Ring entanglement (U_ring): CZ gates are applied in a cyclic manner to entangle adjacent qubits.
          3. Overlap encoding (U_overlap): Each qubit reuploads overlapping features (last 2 of its group and first 2 of
             the next group) using RY (forward channel) then RZ (reverse channel) rotations.
          4. Fusion entanglement (U_fusion): Simulated by applying CZ gates between qubits in the two halves of the
             register (e.g., between qubits 0 and 5, 1 and 6, etc.).
          5. Global entanglement (U_global): CZ gates are applied between every unique pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim = self.n_qubits * self.group_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_dim}.")
        
        # 1. U_primary: Encode each qubit with its corresponding group of 8 features
        for qubit in range(self.n_qubits):
            base_idx = qubit * self.group_size
            for j in range(self.group_size):
                feature_value = x[base_idx + j]
                qml.RX(phi=self.primary_rx_factor * feature_value, wires=[qubit])
                qml.RZ(phi=self.primary_rz_factor * feature_value, wires=[qubit])
        
        # 2. U_ring: Apply cyclic ring entanglement across all qubits
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # 3. U_overlap: Reupload overlapping features on each qubit
        # Overlap for qubit i is defined as the union of:
        #  - Last 2 features of group i (indices: 8*i+6, 8*i+7)
        #  - First 2 features of group (i+1 mod n_qubits) (indices: 8*((i+1)%n_qubits), 8*((i+1)%n_qubits)+1)
        for qubit in range(self.n_qubits):
            # Indices from the current group
            current_group_last = [qubit * self.group_size + 6, qubit * self.group_size + 7]
            # Indices from the next group (with cyclic wrapping)
            next_group = (qubit + 1) % self.n_qubits
            next_group_first = [next_group * self.group_size, next_group * self.group_size + 1]
            overlap_indices = current_group_last + next_group_first
            
            # Forward channel: apply RY rotations using overlapping features
            for idx in overlap_indices:
                qml.RY(phi=self.overlap_ry_factor * x[idx], wires=[qubit])
            
            # Reverse channel: apply RZ rotations using the same overlapping features
            for idx in overlap_indices:
                qml.RZ(phi=self.overlap_rz_factor * x[idx], wires=[qubit])
        
        # 4. U_fusion: Apply fusion entanglement to merge bidirectional information
        # For a 10-qubit system, we fuse information by entangling qubits in the two halves
        for qubit in range(self.n_qubits // 2):
            fusion_partner = qubit + self.n_qubits // 2
            qml.CZ(wires=[qubit, fusion_partner])
        
        # 5. U_global: Apply global entanglement by performing CZ between every unique pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
