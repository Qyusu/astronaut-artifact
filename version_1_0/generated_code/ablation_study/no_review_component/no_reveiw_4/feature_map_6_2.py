import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualReuploadingOverlapFeatureMapV3(BaseFeatureMap):
    """
    Optimized Dual-Reuploading Overlap Feature Map - V3

    This feature map encodes an 80-dimensional input into a 10-qubit circuit (or generally, n_qubits * 8-dimensional input)
    through a two-channel reuploading scheme and several entanglement layers.

    The encoding proceeds as follows:
      1. Primary Encoding: The input is divided into 10 groups (one per qubit), each of 8 features.
         For each qubit i, the primary encoding unitary U_primary^(i)(x) applies sequential rotations:
            R_x(2π * x_j) followed by R_z(2π * x_j) for each feature x_j in group P_i = {8*i, ..., 8*i+7}.
      2. Ring Entanglement: A ring of CZ gates is applied, connecting each qubit to its immediate neighbor in a cyclic fashion.
      3. Overlap Encoding: For each qubit i, overlapping features are defined as the last two features of group i and the first two
         features of group (i+1) mod n_qubits. These are encoded on the same qubit using a dual channel of rotations:
            R_y(π * x_j) followed by R_z(π * x_j) for each overlapping feature.
      4. First Additional Entanglement (U_first): Another ring entanglement layer is applied (similar to step 2).
      5. Second Entanglement (U_second): CZ gates are applied between each qubit and the qubit two positions ahead (cyclic).
      6. Global Entanglement: Finally, CZ gates are applied pairwise between all qubits.

    The overall circuit is given by:
      |Φ(x)⟩ = U_global · U_second · U_first · (⊗_{i=1}^{10} U_overlap^(i)(x)) · U_ring · (⊗_{i=1}^{10} U_primary^(i)(x)) |0⟩^{⊗10}.

    Note:
      - For a 10-qubit device, the input must be 80-dimensional (10 groups × 8 features per group).
      - The rotation angles are scaled by 2π for the primary channel and π for the overlapping channel.
    """
    def __init__(self, n_qubits: int, 
                 primary_rx_factor: float = 2 * np.pi,
                 primary_rz_factor: float = 2 * np.pi,
                 overlap_ry_factor: float = np.pi,
                 overlap_rz_factor: float = np.pi) -> None:
        """
        Initialize the Optimized Dual-Reuploading Overlap Feature Map - V3.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this is typically 10.
            primary_rx_factor (float, optional): Scaling factor for primary Rx rotations. Defaults to 2π.
            primary_rz_factor (float, optional): Scaling factor for primary Rz rotations. Defaults to 2π.
            overlap_ry_factor (float, optional): Scaling factor for overlap Ry rotations. Defaults to π.
            overlap_rz_factor (float, optional): Scaling factor for overlap Rz rotations. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.primary_rx_factor: float = primary_rx_factor
        self.primary_rz_factor: float = primary_rz_factor
        self.overlap_ry_factor: float = overlap_ry_factor
        self.overlap_rz_factor: float = overlap_rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Dual-Reuploading Overlap Feature Map - V3.

        The circuit applies the following steps:
          1. Primary encoding on each qubit using 8 features per qubit with Rx and Rz rotations (scaled by 2π).
          2. A ring entanglement layer using CZ gates between adjacent qubits (cyclic).
          3. Overlap encoding on each qubit using 4 features (last 2 of current group and first 2 of next group),
             via Ry and Rz rotations (scaled by π).
          4. A first additional ring entanglement layer (U_first).
          5. A second entanglement layer (U_second) connecting qubits two apart.
          6. A global entanglement layer connecting every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For a default 10-qubit system, x should have 80 features.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_qubits * 8 ({expected_dim}).")

        # 1. Primary Encoding: For each qubit, apply rotations using its corresponding 8 features.
        for qubit in range(self.n_qubits):
            group_start = 8 * qubit
            for j in range(8):
                feature_index = group_start + j
                # Apply Rx rotation with angle 2π * x[feature_index]
                qml.RX(phi=self.primary_rx_factor * x[feature_index], wires=[qubit])
                # Apply Rz rotation with angle 2π * x[feature_index]
                qml.RZ(phi=self.primary_rz_factor * x[feature_index], wires=[qubit])

        # 2. Ring Entanglement: Connect each qubit with its immediate neighbor (cyclic) using CZ gates.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 3. Overlap Encoding: For each qubit, encode overlapping features using Ry and Rz rotations.
        # Overlap features for qubit i: last 2 features of group i and first 2 features of group (i+1) mod n_qubits.
        for qubit in range(self.n_qubits):
            # Last two features of the current group
            current_group_start = 8 * qubit
            overlap_indices = [current_group_start + 6, current_group_start + 7]
            # First two features of the next group (with cyclic wrapping)
            next_group = (qubit + 1) % self.n_qubits
            next_group_start = 8 * next_group
            overlap_indices.extend([next_group_start, next_group_start + 1])

            for idx in overlap_indices:
                # Apply Ry rotation with angle π * x[idx]
                qml.RY(phi=self.overlap_ry_factor * x[idx], wires=[qubit])
                # Apply Rz rotation with angle π * x[idx]
                qml.RZ(phi=self.overlap_rz_factor * x[idx], wires=[qubit])

        # 4. First Additional Entanglement (U_first): Ring entanglement again via CZ gates.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 5. Second Entanglement (U_second): Connect each qubit with the qubit two positions ahead (cyclic).
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + 2) % self.n_qubits
            qml.CZ(wires=[qubit, target_qubit])

        # 6. Global Entanglement: Apply CZ gates between all pairs of qubits.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
