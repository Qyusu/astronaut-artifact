import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdvancedBidirectionalHierarchicalOverlapReuploadingFeatureMapV7(BaseFeatureMap):
    """
    Advanced Bidirectional Hierarchical Overlap Reuploading Feature Map - V7

    This feature map encodes an 80-dimensional input (post-PCA) by segmenting it into 10 groups of 8 features,
    each associated with one of the 10 qubits. The circuit applies a fixed, non-trainable linear encoding with the
    following steps:

      1. U_primary: For each qubit i, the 8 features in group i are encoded with RX and RZ rotations
         (angles = 2π·x), i.e.,
           U_primary^(i)(x) = ∏_{j in P_i} [ RX(2π·x_j)  followed by  RZ(2π·x_j) ],
         where P_i = {8*i, ..., 8*i+7} (using 0-indexing).

      2. U_ring: A ring entanglement layer is applied by connecting each qubit with its cyclic neighbor
         using CZ gates, i.e., for each qubit i, apply CZ between qubit i and qubit (i+1) mod 10.

      3. U_overlap: To capture transitional information between groups, overlapping features are reuploaded
         via two channels on each qubit. For qubit i:
           - The forward channel uses the last two features of group i (indices 8*i+6 and 8*i+7) with RY rotations scaled by π.
           - The reverse channel uses the first two features of the next group (group (i+1) mod 10, indices 8*((i+1) mod 10) and 8*((i+1) mod 10)+1) with RZ rotations scaled by π.
         Their combined effect constitutes U_overlap^(i)(x).

      4. U_fusion: An inter-channel fusion layer is applied to hierarchically integrate the bidirectional overlapping
         encodings. In this implementation, owing to hardware constraints (a 10-qubit simulator), we simulate
         the fusion by pairing qubits. For a system with an even number of qubits, we use the pairing
         (i, i + n_qubits/2) for i in 0,...,(n_qubits/2 - 1) and apply CZ gates on those pairs.

      5. U_global: Finally, a global entanglement layer is applied via CZ gates between every unique pair of qubits
         to ensure comprehensive mixing of the quantum state.

    Overall, the state transformation is given by:
      |Φ(x)⟩ = U_global · U_fusion · ( ⨂_{i=1}^{10} U_overlap^(i)(x) ) · U_ring · ( ⨂_{i=1}^{10} U_primary^(i)(x) ) · |0⟩^(⊗10)

    Note: The input x must be an 80-dimensional NumPy array with values normalized in [0, 1].
    """

    def __init__(self, n_qubits: int, 
                 primary_rx_factor: float = 2 * np.pi, 
                 primary_rz_factor: float = 2 * np.pi, 
                 overlap_ry_factor: float = np.pi, 
                 overlap_rz_factor: float = np.pi) -> None:
        """
        Initialize the Advanced Bidirectional Hierarchical Overlap Reuploading Feature Map - V7.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input segmented into groups of 8, n_qubits should be 10.
            primary_rx_factor (float, optional): Scaling factor for RX rotations in primary encoding. Defaults to 2π.
            primary_rz_factor (float, optional): Scaling factor for RZ rotations in primary encoding. Defaults to 2π.
            overlap_ry_factor (float, optional): Scaling factor for RY rotations in the forward overlap channel. Defaults to π.
            overlap_rz_factor (float, optional): Scaling factor for RZ rotations in the reverse overlap channel. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # In this design, the input dimension must equal n_qubits * 8 (i.e., 80 for 10-qubit systems).
        self.group_size: int = 8
        
        # Scaling factors for the primary and overlap encodings
        self.primary_rx_factor: float = primary_rx_factor
        self.primary_rz_factor: float = primary_rz_factor
        self.overlap_ry_factor: float = overlap_ry_factor
        self.overlap_rz_factor: float = overlap_rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Advanced Bidirectional Hierarchical Overlap Reuploading Feature Map - V7.

        The circuit applies the following sequence:
          1. Primary encoding on each qubit using RX and RZ rotations with angles 2π·x.
          2. A ring entanglement layer (cyclic CZ gates) connecting adjacent qubits.
          3. Overlap encoding on each qubit using:
             - RY rotations (forward channel) with the last two features of its own group.
             - RZ rotations (reverse channel) with the first two features of the next group (cyclically).
          4. Inter-channel fusion via CZ gates between paired qubits (simulated fusion channel).
          5. A global entanglement layer connecting every unique pair of qubits using CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8, )
        """
        expected_dim = self.n_qubits * self.group_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_dim}.")
        
        # 1. Primary encoding: Each qubit i gets its group of 8 features encoded by RX and RZ rotations.
        for qubit in range(self.n_qubits):
            group_start = qubit * self.group_size
            for j in range(self.group_size):
                feature_value = x[group_start + j]
                qml.RX(phi=self.primary_rx_factor * feature_value, wires=[qubit])
                qml.RZ(phi=self.primary_rz_factor * feature_value, wires=[qubit])
        
        # 2. U_ring: Ring entanglement layer: Connect each qubit to its cyclic neighbor using CZ.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # 3. U_overlap: Overlap encoding to incorporate transitional information.
        # For each qubit, use two sets of overlapping features:
        #   - Forward channel: Last 2 features of its own group (indices: group_start+6, group_start+7) with RY rotations.
        #   - Reverse channel: First 2 features of the next group's features (indices: next_group*group_size, next_group*group_size+1) with RZ rotations.
        for qubit in range(self.n_qubits):
            group_start = qubit * self.group_size
            # Forward channel (using own group's last two features):
            for offset in [6, 7]:
                feature_value = x[group_start + offset]
                qml.RY(phi=self.overlap_ry_factor * feature_value, wires=[qubit])
            
            # Reverse channel (using next group's first two features):
            next_group = (qubit + 1) % self.n_qubits
            next_group_start = next_group * self.group_size
            for offset in [0, 1]:
                feature_value = x[next_group_start + offset]
                qml.RZ(phi=self.overlap_rz_factor * feature_value, wires=[qubit])
        
        # 4. U_fusion: Inter-channel fusion layer to hierarchically integrate overlapping encodings.
        # In a two-channel encoding one would fuse the two channels per qubit.
        # Here, we simulate fusion by pairing qubits across the register.
        # For an even number of qubits, pair qubit i with qubit (i + n_qubits/2) for i in 0,...,(n_qubits/2 - 1).
        partner_offset = self.n_qubits // 2
        for qubit in range(self.n_qubits // 2):
            fusion_partner = (qubit + partner_offset) % self.n_qubits
            qml.CZ(wires=[qubit, fusion_partner])
        
        # 5. U_global: Global entanglement layer connecting every unique pair of qubits via CZ gates.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
