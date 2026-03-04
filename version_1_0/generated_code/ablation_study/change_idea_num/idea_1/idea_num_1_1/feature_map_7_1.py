import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GloballyIntegratedAdaptiveFeatureMap(BaseFeatureMap):
    """Globally Integrated Adaptive Feature Map.

    This feature map divides the 80-dimensional input into four non-overlapping blocks (each of 20 features).
    In Blocks 1, 2, and 4, each of the 10 qubits is rotated in a fixed RZ-RY sequence with rotation angles
    given by 2π multiplied by the corresponding input feature and an adaptive scaling factor S_k
    (derived from the block’s variance statistics). Block 3 applies a controlled variation by switching the
    rotation order to RY-RZ and adds a fixed phase offset δ to the RZ rotation. 

    After the rotations in each block, a local star entanglement layer is applied where a designated central qubit
    (implemented here as qubit 0) is connected via controlled-Z (CZ) gates to all other qubits, promoting
    robust intra-block correlations. Finally, a global entanglement layer is applied over all qubits via a fully-
    connected CZ network to integrate block-level information and enhance kernel discrimination.

    A block-wise normalization of the PCA-reduced features is performed prior to applying the adaptive scaling
    factors, ensuring that each block's features are on a comparable scale and mitigating the influence of outliers.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 4, scaling_factors: list = None, delta: float = np.pi/4) -> None:
        """Initialize the Globally Integrated Adaptive Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_blocks (int, optional): Number of blocks the input is divided into. Default is 4.
            scaling_factors (list, optional): A list of adaptive scaling factors [S_1, S_2, S_3, S_4] for each block.
                                              If None, each scaling factor is set to 1.0.
            delta (float, optional): Fixed phase offset added to the RZ rotation in block 3. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        if scaling_factors is None:
            self.scaling_factors = [1.0, 1.0, 1.0, 1.0]
        else:
            self.scaling_factors = scaling_factors
        self.delta = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Globally Integrated Adaptive Feature Map.

        The 80-dimensional input vector x is first partitioned into four non-overlapping blocks of 20 features each.
        For each block k (k = 1,...,4):
          - A block-wise normalization is performed on the 20 features to ensure comparable scaling across blocks.
          - For blocks 1, 2, and 4 (k ≠ 3): each qubit j (j = 1,...,10, 0-indexed) is rotated with:
                RZ(2π * S_k * normalized_feature_{2j}) followed by RY(2π * S_k * normalized_feature_{2j+1}).
          - For block 3 (k = 3): each qubit j is rotated with a reversed order:
                RY(2π * S_3 * normalized_feature_{2j}) followed by
                RZ(2π * S_3 * (normalized_feature_{2j+1} + δ)).
          - Immediately following the rotations in each block, a local star entanglement layer is applied using CZ gates
            between a designated central qubit (qubit 0) and every other qubit.
        After processing all blocks, a final global entanglement layer is applied where CZ gates are executed
        between every pair of qubits to fully integrate the block information.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Process each block
        for block in range(self.n_blocks):
            block_offset = block * 20
            # Extract the block features (20 features per block)
            block_features = x[block_offset:block_offset + 20]
            # Perform block-wise normalization (L2 norm)
            norm_val = np.linalg.norm(block_features)
            if norm_val < 1e-10:
                norm_val = 1.0
            normalized_block = block_features / norm_val

            # Apply rotations for each qubit in the current block
            for j in range(self.n_qubits):
                if block != 2:  # Blocks 1, 2, and 4 use RZ-RY order
                    angle_rz = 2 * np.pi * self.scaling_factors[block] * normalized_block[2 * j]
                    angle_ry = 2 * np.pi * self.scaling_factors[block] * normalized_block[2 * j + 1]
                    qml.RZ(phi=angle_rz, wires=[j])
                    qml.RY(phi=angle_ry, wires=[j])
                else:  # Block 3 uses RY-RZ order with an added phase offset δ in the RZ rotation
                    angle_ry = 2 * np.pi * self.scaling_factors[block] * normalized_block[2 * j]
                    angle_rz = 2 * np.pi * self.scaling_factors[block] * (normalized_block[2 * j + 1] + self.delta)
                    qml.RY(phi=angle_ry, wires=[j])
                    qml.RZ(phi=angle_rz, wires=[j])
            
            # Apply local star entanglement: central qubit (qubit 0) entangled with all other qubits
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
        
        # Apply final global entanglement: Fully-connected CZ network among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
