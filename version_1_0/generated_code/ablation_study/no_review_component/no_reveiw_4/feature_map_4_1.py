import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedGlobalStarAndRingEntanglementFeatureMap(BaseFeatureMap):
    """
    Refined Global-Star and Ring Entanglement Feature Map

    This feature map partitions an 80-dimensional normalized input vector into several sequential blocks, 
    and encodes each block across all qubits using fixed non-trainable rotations. For each block, the encoding 
    stage (U_reupload) applies Ry and Rz rotations to each qubit using a unique feature from the block. 
    A star entanglement layer (U_star) then entangles qubit 0 (the hub) with all the other qubits using CZ gates, 
    followed by a ring entanglement layer (U_ring) that couples each qubit to its neighbor in a cyclic fashion. 
    After processing all blocks, a final ring entanglement (U_final) is applied across all qubits.

    The overall circuit is given by:
      |Φ(x)⟩ = U_final ∏₍ⱼ₌₁₎^(n_blocks) [ U_ring^(j) · U_star^(j) · U_reupload^(j) ] |0⟩^(⊗ n_qubits)

    For an 80-dimensional input and a 10-qubit system, the input is partitioned into 8 blocks of 10 features each.
    
    Note:
      - This implementation assumes that the input dimension is an integer multiple of the number of qubits.
      - The rotations are implemented as: Ry(π*x) and Rz(2π*x).
      - The star layer entangles qubit 0 with the remaining qubits.
      - The ring layers use cyclic boundary conditions.
    """

    def __init__(self, n_qubits: int) -> None:
        """
        Initialize the Refined Global-Star and Ring Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should divide 80 evenly.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Refined Global-Star and Ring Entanglement Feature Map.

        The circuit performs the following steps for each block of encoding:
          1. U_reupload: For each qubit i, apply Ry(π*x_feature) and Rz(2π*x_feature), where the feature is selected from
             the current block. Each block uses a unique set of n_qubits features. 
          2. U_star: Apply a star entanglement layer by entangling qubit 0 (hub) with all other qubits using CZ gates.
          3. U_ring: Apply a ring entanglement layer that couples each qubit i with its neighbor (i+1) modulo n_qubits using CZ gates.
          4. U_final: After processing all blocks, apply a final ring entanglement layer across all qubits.

        Args:
            x (np.ndarray): Input feature vector. Its length must be an integer multiple of n_qubits (e.g., 80 for 10 qubits).
        """
        total_features = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input feature vector length ({total_features}) must be a multiple of the number of qubits ({self.n_qubits}).")

        n_blocks = total_features // self.n_qubits

        # Process each encoding block
        for j in range(n_blocks):
            block_start = j * self.n_qubits
            # U_reupload^(j): Apply rotations to each qubit using features from the current block
            for i in range(self.n_qubits):
                feature_val = x[block_start + i]
                # Apply Ry rotation with angle π * x
                qml.RY(phi=np.pi * feature_val, wires=[i])
                # Apply Rz rotation with angle 2π * x
                qml.RZ(phi=2 * np.pi * feature_val, wires=[i])

            # U_star^(j): Star entanglement with qubit 0 as the hub
            for i in range(1, self.n_qubits):
                qml.CZ(wires=[0, i])

            # U_ring^(j): Ring entanglement using cyclic boundary conditions
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_qubit])

        # U_final: Concluding ring entanglement layer across all qubits
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, next_qubit])
