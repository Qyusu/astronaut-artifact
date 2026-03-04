import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class IntegratedOverlapReuploadingWithEnhancedPreFusionGlobalConsolidationV5(BaseFeatureMap):
    """
    Integrated Overlap Reuploading with Enhanced Pre-Fusion and Global Consolidation - V5

    This feature map implements the following steps on an 80-dimensional input (PCA-reduced), partitioned into
    10 groups of 8 features, and executed on a 10-qubit simulator:

      1. Primary Encoding:
         For each qubit i (i=0,...,9), the corresponding 8 features in group i are encoded using RX and RZ rotations
         with angles 2π*x. Formally, for group i, 
             U_primary^(i)(x) = ∏₍ⱼ₌₁₎⁸ [ RX(2π·x_j) followed by RZ(2π·x_j) ].

      2. Ring Entanglement (U_ring):
         Apply CZ gates between each qubit and its immediate neighbor in a cyclic fashion
         (i.e., qubit i with qubit (i+1) mod 10).

      3. Enhanced Pre-Fusion (U_pre-fuse):
         Apply next-nearest-neighbor entanglement by applying CZ gates between each qubit and the qubit two positions ahead
         in a cyclic order (i.e., qubit i with qubit (i+2) mod 10).

      4. Overlap Reuploading:
         For each qubit i, reupload overlapping features defined as the union of the last two features of group i and the
         first two features of group (i+1) mod 10 using RY rotations with angle π*x.

      5. Final Local Entanglement (U_final):
         Again, apply a ring entanglement layer by applying CZ gates between each qubit and its adjacent neighbor.

      6. Global Entanglement (U_global):
         Finally, apply all-to-all entanglement by applying CZ gates between every unique pair of qubits.

    The complete feature map is given by:

      |Φ(x)⟩ = U_global · U_final · ( ⨂₍ᵢ₌₁₎¹⁰ U_overlap^(i)(x) ) · U_pre-fuse · U_ring · ( ⨂₍ᵢ₌₁₎¹⁰ U_primary^(i)(x) ) |0⟩^(⊗10)

    where the rotations use fixed scaling factors and no additional trainable parameters are introduced.
    """
    def __init__(self, n_qubits: int, primary_rx_factor: float = 2 * np.pi, primary_rz_factor: float = 2 * np.pi, overlap_ry_factor: float = np.pi) -> None:
        """
        Initialize the Integrated Overlap Reuploading with Enhanced Pre-Fusion and Global Consolidation - V5 feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            primary_rx_factor (float, optional): Scaling factor for RX rotations in the primary encoding. Defaults to 2π.
            primary_rz_factor (float, optional): Scaling factor for RZ rotations in the primary encoding. Defaults to 2π.
            overlap_ry_factor (float, optional): Scaling factor for RY rotations in the overlapping reuploading. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # For an 80-dimensional input divided into 10 groups, each group has 8 features.
        self.n_groups: int = 10
        self.group_size: int = 8
        
        # Rotation scaling factors for primary encoding and overlapping reuploading
        self.primary_rx_factor: float = primary_rx_factor
        self.primary_rz_factor: float = primary_rz_factor
        self.overlap_ry_factor: float = overlap_ry_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Integrated Overlap Reuploading with Enhanced Pre-Fusion and Global Consolidation - V5 feature map.

        The circuit performs the following operations sequentially:
          1. Primary Encoding: Encodes 10 groups of 8 features using RX and RZ rotations on each corresponding qubit.
          2. U_ring: Applies a ring entanglement layer via adjacent CZ gates.
          3. U_pre-fuse: Applies enhanced pre-fusion via next-nearest neighbor CZ gates.
          4. Overlap Reuploading: Reuploads overlapping features (last 2 of current group and first 2 of next group) with RY rotations.
          5. U_final: Applies a final ring entanglement layer via adjacent CZ gates.
          6. U_global: Applies global entanglement by entangling every pair of qubits with CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim = self.n_groups * self.group_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_groups * group_size ({expected_dim}).")

        # 1. Primary Encoding on each qubit using its group of 8 features
        for qubit in range(self.n_qubits):
            group_start = qubit * self.group_size
            for offset in range(self.group_size):
                feature_index = group_start + offset
                # Apply RX rotation with angle 2π * x for the feature
                qml.RX(phi=self.primary_rx_factor * x[feature_index], wires=[qubit])
                # Apply RZ rotation with angle 2π * x for the feature
                qml.RZ(phi=self.primary_rz_factor * x[feature_index], wires=[qubit])
        
        # 2. U_ring: Apply ring entanglement (adjacent qubits) using CZ gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # 3. U_pre-fuse: Enhanced pre-fusion layer using next-nearest neighbor CZ gates
        for qubit in range(self.n_qubits):
            partner = (qubit + 2) % self.n_qubits
            qml.CZ(wires=[qubit, partner])
        
        # 4. Overlap Reuploading: Reupload overlapping features on each qubit using RY rotations
        # For each qubit, overlap features are the last two of its group and the first two of the next group (cyclically)
        for qubit in range(self.n_qubits):
            # Last two features of current group
            current_group_start = qubit * self.group_size
            feature_idx_1 = current_group_start + 6
            feature_idx_2 = current_group_start + 7
            qml.RY(phi=self.overlap_ry_factor * x[feature_idx_1], wires=[qubit])
            qml.RY(phi=self.overlap_ry_factor * x[feature_idx_2], wires=[qubit])
            
            # First two features of the next group (with cyclic wrapping)
            next_group = (qubit + 1) % self.n_qubits
            next_group_start = next_group * self.group_size
            feature_idx_3 = next_group_start + 0
            feature_idx_4 = next_group_start + 1
            qml.RY(phi=self.overlap_ry_factor * x[feature_idx_3], wires=[qubit])
            qml.RY(phi=self.overlap_ry_factor * x[feature_idx_4], wires=[qubit])
        
        # 5. U_final: Final entanglement layer (ring entanglement) using adjacent CZ gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # 6. U_global: Global entanglement layer, applying CZ gates between every unique pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
