import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Sequential Cascade RY Feature Map with Hierarchical Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input vector by partitioning it into
    8 blocks of 10 features each. Within each block, every one of the 10 qubits is rotated about the Y-axis
    by an angle equal to π multiplied by its corresponding (normalized) feature. Immediately after the
    RY rotations in a block, a cyclic (ring-based) entanglement is created by applying controlled-Z (CZ)
    gates between each qubit and its neighbor (with periodic boundary conditions).

    To integrate correlations between different blocks, the design applies a two-layer cascade of
    inter-block (hierarchical) entangling operations. The first cascade layer is intended to connect the
    (virtual) adjacent blocks, while the second cascade layer connects blocks separated by one intermediary.
    In this implementation on a 10-qubit simulator (i.e. using data re-uploading), these hierarchical
    entanglement layers are simulated by applying fixed CZ layers with the specified offsets.

    Hyperparameters:
      - n_qubits (int): number of qubits; for this feature map, typically 10.
      - blocks (int): number of sequential blocks (default is 8, to encode 80 features in blocks of 10).
      - features_per_block (int): number of features per block (default is 10).
      - cascade_offset1 (int): offset used in the first cascade layer (default is 5).
      - cascade_offset2 (int): offset used in the second cascade layer (default is 3).

    Note:
      Although the original design is agnostic to the number of qubits, here the circuit is executed on a
      10-qubit simulator. All gate parameters are fixed (non-trainable) and scaled by π times the input
      feature values, which are assumed to be normalized in [0, 1].
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, 
                 cascade_offset1: int = 5, cascade_offset2: int = 3) -> None:
        """
        Initialize the Sequential Cascade RY Feature Map with Hierarchical Entanglement.

        Args:
            n_qubits (int): Number of qubits. For this circuit, it is expected to be 10.
            blocks (int, optional): Number of blocks to partition the input data. Defaults to 8.
            features_per_block (int, optional): Number of features per block. Defaults to 10.
            cascade_offset1 (int, optional): Offset for the first cascade entanglement layer. Defaults to 5.
            cascade_offset2 (int, optional): Offset for the second cascade entanglement layer. Defaults to 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.cascade_offset1: int = cascade_offset1
        self.cascade_offset2: int = cascade_offset2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Sequential Cascade RY Feature Map with Hierarchical Entanglement.

        The input data x is assumed to be an 80-dimensional vector (obtained via PCA) with values in [0, 1].
        The circuit processes the input in 8 sequential blocks, each acting on the same 10 qubits by re-uploading
        the data. In each block, the following steps are performed:
          1. Apply RY rotations on each qubit with angles π * x_feature.
          2. Create intra-block cyclic entanglement by applying CZ gates in a ring topology among the 10 qubits.

        After processing all blocks, two cascade layers implement hierarchical inter-block entanglement:
          - The first cascade layer applies CZ gates with a fixed offset (cascade_offset1) to simulate coupling
            between adjacent blocks.
          - The second cascade layer applies CZ gates with a different fixed offset (cascade_offset2) to simulate
            coupling between blocks separated by one intermediary.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        expected_dim = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be {expected_dim}-dimensional.")

        # Process each block sequentially
        for g in range(self.blocks):
            start_idx: int = g * self.features_per_block
            # Apply local RY rotations for the current block
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_idx + i]
                qml.RY(phi=angle, wires=[i])
            
            # Apply intra-block cyclic (ring) entanglement using CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])
        
        # First cascade layer: simulate inter-group entanglement between adjacent blocks
        # (in a full register implementation, this would connect corresponding qubits across neighboring blocks).
        for i in range(self.n_qubits):
            partner: int = (i + self.cascade_offset1) % self.n_qubits
            qml.CZ(wires=[i, partner])
        
        # Second cascade layer: simulate inter-group entanglement between blocks separated by one intermediary
        for i in range(self.n_qubits):
            partner: int = (i + self.cascade_offset2) % self.n_qubits
            qml.CZ(wires=[i, partner])
        
        # End of feature map circuit
        return
