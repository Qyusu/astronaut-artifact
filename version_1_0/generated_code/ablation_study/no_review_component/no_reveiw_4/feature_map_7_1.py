import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveModularReuploadingFeatureMap(BaseFeatureMap):
    """
    Adaptive Modular Reuploading Feature Map

    This feature map takes an 80-dimensional PCA-reduced input and (in a realistically adaptive
    implementation) groups features into 8 blocks based on intra-block correlations. In each block,
    every qubit is encoded with fixed rotations: R_y(π * x) and R_z(2π * x). 
    
    The circuit architecture for a 10-qubit system is as follows:
      - The 80 input features are assumed to be grouped into 8 blocks (each of size 10).
      - For each pair of blocks (total 4 pairs), the following steps are applied:
           1. U_reupload^(2k-1): For each qubit, apply R_y(π * x) and then R_z(2π * x) using the features from the first block in the pair.
           2. U_reupload^(2k): For each qubit, apply R_y(π * x) and then R_z(2π * x) using the features from the second block in the pair.
           3. U_ring: A local ring entanglement is applied via CZ gates connecting adjacent qubits in a cyclic pattern.
           4. U_star: A star entanglement layer where a designated hub (qubit 0 in 0-index, corresponding to qubit 1 in 1-indexed notation)
                      entangles with all other qubits via CZ gates.
      - Finally, a global entanglement layer U_global is applied by entangling every pair of qubits with a CZ gate.

    Overall, the circuit implements
        |Φ(x)⟩ = U_global ∏_(k=1)^4 [ U_star · U_ring · ( U_reupload^(2k-1)(x) ⊗ U_reupload^(2k)(x) ) ] |0⟩^(⊗10).

    Note:
      - The current implementation uses sequential grouping as a proxy for an adaptive correlation analysis.
      - The rotations are non-trainable and fixed (using π and 2π scaling for R_y and R_z respectively).
      - This feature map is designed to be executed on a 10-qubit simulator with an 80-dimensional input.
    """
    def __init__(self, n_qubits: int, 
                 reupload_ry_factor: float = np.pi, 
                 reupload_rz_factor: float = 2 * np.pi) -> None:
        """
        Initialize the Adaptive Modular Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this should be 10.
            reupload_ry_factor (float, optional): Scaling factor for R_y rotations. Defaults to π.
            reupload_rz_factor (float, optional): Scaling factor for R_z rotations. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # For an 80-dimensional input, we assume 8 blocks (each of size 10, matching n_qubits).
        self.n_blocks: int = 8
        self.block_size: int = 10
        self.reupload_ry_factor: float = reupload_ry_factor
        self.reupload_rz_factor: float = reupload_rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adaptive Modular Reuploading Feature Map.

        The circuit applies fixed rotations and entanglement layers as follows:
          1. The 80-dimensional input is partitioned into 8 blocks (each of size 10).
          2. For each pair of blocks (total 4 pairs):
                a. Apply U_reupload^(2k-1): for each qubit, perform R_y and R_z rotations using the features from the first block of the pair.
                b. Apply U_reupload^(2k): for each qubit, perform R_y and R_z rotations using the features from the second block of the pair.
                c. Apply a local ring entanglement (U_ring) connecting adjacent qubits in a cyclic manner.
                d. Apply a star entanglement (U_star) with qubit 0 as the hub, entangling it with all other qubits.
          3. Finally, apply a global entanglement layer (U_global) that entangles every pair of qubits with CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim = self.n_blocks * self.block_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_blocks * block_size ({expected_dim}).")

        # There are 4 pairs of blocks (total 8 blocks).
        n_pairs = self.n_blocks // 2
        
        for pair in range(n_pairs):
            # Determine block indices for the current pair
            block1 = 2 * pair      # 0-indexed (corresponds to U_reupload^(2k-1))
            block2 = 2 * pair + 1  # corresponds to U_reupload^(2k)

            # U_reupload^(2k-1): Apply fixed rotations for block1 on all qubits
            start_idx = block1 * self.block_size
            for qubit in range(self.n_qubits):
                feature_index = start_idx + qubit
                # Apply R_y rotation with angle π * x[feature_index]
                qml.RY(phi=self.reupload_ry_factor * x[feature_index], wires=[qubit])
                # Apply R_z rotation with angle 2π * x[feature_index]
                qml.RZ(phi=self.reupload_rz_factor * x[feature_index], wires=[qubit])

            # U_reupload^(2k): Apply fixed rotations for block2 on all qubits
            start_idx = block2 * self.block_size
            for qubit in range(self.n_qubits):
                feature_index = start_idx + qubit
                qml.RY(phi=self.reupload_ry_factor * x[feature_index], wires=[qubit])
                qml.RZ(phi=self.reupload_rz_factor * x[feature_index], wires=[qubit])

            # U_ring: Local ring entanglement layer connecting adjacent qubits cyclically
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # U_star: Star entanglement layer with qubit 0 as the hub (corresponds to qubit 1 in 1-indexing)
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])

        # U_global: Global entanglement layer connecting every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
