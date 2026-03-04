import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SequentialOverlappingReuploadingFeatureMap(BaseFeatureMap):
    """
    Sequential Overlapping Reuploading Feature Map

    This feature map implements a two-stage encoding strategy for an 80-dimensional PCA-reduced input.
    
    In the first stage, the input is divided into non-overlapping primary groups, each of size 8, and
    each group is encoded on a corresponding qubit using Rx and Rz rotations with angles 2π·x.
    
    A ring entanglement layer (U_ring) is then applied via CZ gates connecting each qubit to its
    neighbor in a cyclic fashion, which mixes the feature representations locally.
    
    In the second stage, overlapping features are reuploaded on each qubit. For qubit i, the overlapping
    features are defined as the last two features from its primary group and the first two features from the
    next group (with cyclic boundary conditions). These features are encoded via Ry rotations with angle π·x.
    
    Finally, a concluding ring entanglement layer (U_final) is applied to consolidate both the primary
    and overlapping encodings.

    The overall circuit is given by:
        |Φ(x)⟩ = U_final ( ⨂[i=1 to 10] U_overlap^(i)(x) ) U_ring ( ⨂[i=1 to 10] U_primary^(i)(x) ) |0⟩^(⊗10)
    where:
        U_primary^(i)(x) = ∏_{j ∈ P_i} [ R_x(2π·x_j) R_z(2π·x_j) ], with P_i = {8(i-1), ..., 8i-1} (0-indexed)
        U_overlap^(i)(x) = ∏_{j ∈ O_i} R_y(π·x_j), with O_i = {last two features of group i} ∪ {first two features of group i+1 (cyclic)}
        U_ring = ∏_{i=1}^{10} CZ(i, (i mod 10)+1) and U_final is defined analogously.

    Note:
        - This implementation assumes that the input feature vector length is exactly n_qubits * 8 (i.e., 80 for 10 qubits).
        - The rotation angles for the primary encoding are fixed as 2π·x for both Rx and Rz rotations.
        - The overlapping encoding uses Ry rotations with angle π·x.
    """

    def __init__(self, n_qubits: int, primary_rx_factor: float = 2 * np.pi, primary_rz_factor: float = 2 * np.pi, overlap_ry_factor: float = np.pi) -> None:
        """
        Initialize the Sequential Overlapping Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            primary_rx_factor (float, optional): Multiplicative factor for the Rx rotations in primary encoding. Defaults to 2π.
            primary_rz_factor (float, optional): Multiplicative factor for the Rz rotations in primary encoding. Defaults to 2π.
            overlap_ry_factor (float, optional): Multiplicative factor for the Ry rotations in overlapping reuploading. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.primary_rx_factor: float = primary_rx_factor
        self.primary_rz_factor: float = primary_rz_factor
        self.overlap_ry_factor: float = overlap_ry_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Sequential Overlapping Reuploading Feature Map.

        The procedure is as follows:
          1. Primary Encoding: Divide the 80-dimensional input into n_qubits non-overlapping groups (each of size 8).
             For qubit i, apply Rx(2π·x) and Rz(2π·x) rotations sequentially for all features in group i.
          2. Ring Entanglement: Apply a CZ gate between each qubit and its neighbor (cyclic), forming a ring.
          3. Overlapping Reuploading: For each qubit i, reupload overlapping features (the last two of its group and the first two
             of the next group (cyclic)) using Ry(π·x) rotations.
          4. Final Ring Entanglement: Apply another ring entanglement layer using CZ gates across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For 10 qubits, the input length must be 80.
        """
        total_features = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input feature vector length ({total_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        group_size = total_features // self.n_qubits
        if group_size < 4:
            raise ValueError("Each primary group must contain at least 4 features for overlapping encoding (last two and first two features).")

        # Stage 1: Primary Encoding using Rx and Rz rotations
        for qubit in range(self.n_qubits):
            group_start = qubit * group_size
            group_end = group_start + group_size
            for idx in range(group_start, group_end):
                feature_val = x[idx]
                # Apply Rx rotation with angle 2π * x
                qml.RX(phi=self.primary_rx_factor * feature_val, wires=[qubit])
                # Apply Rz rotation with angle 2π * x
                qml.RZ(phi=self.primary_rz_factor * feature_val, wires=[qubit])

        # Stage 2: First Ring Entanglement Layer (U_ring)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # Stage 3: Overlapping Reuploading using Ry rotations
        for qubit in range(self.n_qubits):
            # Current group's overlapping features: last two features
            group_start = qubit * group_size
            group_end = group_start + group_size
            current_overlap_indices = [group_end - 2, group_end - 1]
            
            # Next group's overlapping features: first two features (cyclic next group)
            next_qubit = (qubit + 1) % self.n_qubits
            next_group_start = next_qubit * group_size
            next_overlap_indices = [next_group_start, next_group_start + 1]
            
            # Combine overlapping indices
            overlap_indices = current_overlap_indices + next_overlap_indices
            
            for idx in overlap_indices:
                feature_val = x[idx]
                qml.RY(phi=self.overlap_ry_factor * feature_val, wires=[qubit])

        # Stage 4: Final Ring Entanglement Layer (U_final)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
