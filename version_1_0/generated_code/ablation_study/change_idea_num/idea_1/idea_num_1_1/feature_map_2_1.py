import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class HybridDynamicEncodingFeatureMap(BaseFeatureMap):
    """Hybrid Dynamic Encoding Feature Map.

    This feature map partitions an 80-dimensional input vector into four disjoint blocks of 20 features each.
    Within each block, 10 qubits are subjected to two successive rotations: first an RZ rotation followed by an RY rotation.
    For odd-numbered blocks (1 and 3), the mapping is straightforward; for qubit j, the feature pair used is:
        f^(1) = x[20*(r) + 2*j] and f^(2) = x[20*(r) + 2*j + 1], where r is the block index starting at 0.
    For even-numbered blocks (2 and 4), a cyclic permutation with a fixed shift of 3 is applied,
    so that for qubit j the features are remapped via:
        p = ((j + 3) mod 10)
        f^(1) = x[20*r + 2*p] and f^(2) = x[20*r + 2*p + 1].
    After applying the rotations, a star entanglement pattern is implemented by applying controlled-Z (CZ) gates
    between qubit 0 and every other qubit. The rotations use a scaling factor (default 2π) to map the features
    linearly to rotation angles.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 4, scaling_factor: float = 2 * np.pi) -> None:
        """Initialize the Hybrid Dynamic Encoding Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the input vector. Default is 4.
            scaling_factor (float, optional): Scaling factor for mapping features to rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = n_blocks
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hybrid Dynamic Encoding Feature Map.

        This method partitions the 80-dimensional input vector x into four blocks of 20 features each.
        In each block, every one of the 10 qubits undergoes two rotations:
            - An RZ rotation with angle = scaling_factor * feature_value
            - Followed by an RY rotation with angle = scaling_factor * feature_value
        The feature assignment depends on the block index:
            For odd-numbered blocks (1 and 3, i.e. block indices 0 and 2):
                Qubit j encodes features:
                    f^(1) = x[20*r + 2*j] and f^(2) = x[20*r + 2*j + 1]
            For even-numbered blocks (2 and 4, i.e. block indices 1 and 3):
                A cyclic permutation with a fixed shift of 3 is applied:
                    p = ((j + 3) mod 10)
                and qubit j encodes features:
                    f^(1) = x[20*r + 2*p] and f^(2) = x[20*r + 2*p + 1]
        After the rotations, a star entanglement layer is applied using CZ gates between qubit 0 and each of the other qubits.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        block_size = 20  # Each block contains 20 features
        
        # Iterate over each block
        for block in range(self.n_blocks):
            block_offset = block * block_size  # Starting index for the current block in x
            
            # Data encoding: apply rotations for each qubit
            for j in range(self.n_qubits):
                if (block + 1) % 2 == 1:  # Odd-numbered block (block 1 and 3 when counting from 1)
                    # Direct assignment
                    feature_index_rz = block_offset + 2 * j
                    feature_index_ry = block_offset + 2 * j + 1
                else:  # Even-numbered block (block 2 and 4 when counting from 1)
                    # Apply a cyclic permutation with shift of 3
                    permuted_j = (j + 3) % self.n_qubits
                    feature_index_rz = block_offset + 2 * permuted_j
                    feature_index_ry = block_offset + 2 * permuted_j + 1
                
                # Compute rotation angles using the scaling factor
                angle_rz = self.scaling_factor * x[feature_index_rz]
                angle_ry = self.scaling_factor * x[feature_index_ry]
                
                # Apply the RZ and RY rotations on qubit j
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RY(phi=angle_ry, wires=[j])
            
            # Star entanglement: apply CZ gates between qubit 0 and all other qubits
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
