import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if necessary

class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Block Ladder Map feature map class.

    This feature map partitions the 80 input features into 8 blocks (each of size 10),
    and for each block, applies R_y rotations to the 10 qubits scaled by a fixed parameter λ,
    followed by a CNOT ladder entanglement to capture local intra-block correlations.
    After all blocks are processed, a global entanglement layer composed of fixed CZ gates
    arranged in an optimized connectivity pattern is applied to capture inter-block correlations.

    The overall transformation is given by:

        Φ(x) = E_global ∏_{l=1}^{8} (E_CNOT^(l) · (⊗_{j=1}^{10} R_y(λ · x_{10(l-1)+j}))) |0⟩^{⊗10}

    where λ is a non-trainable scaling parameter (default: 2π).
    """
    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Hierarchical Block Ladder Map feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (should be 10 for this feature map).
            lambda_val (float, optional): Scaling parameter used in Ry rotations. Default is 2π.
            n_blocks (int, optional): Number of blocks to partition the input features. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Create the Hierarchical Block Ladder quantum feature map.

        The input 80-dimensional feature vector x is partitioned into n_blocks blocks with each
        containing n_qubits features. In each block, each feature is encoded onto a qubit with an
        Ry rotation scaled by lambda_val. A CNOT ladder is applied after the rotations in each block.
        Finally, a global entanglement layer using CZ gates (connecting non-adjacent qubits) is applied.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * self.n_blocks
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # Process each block separately
        for block in range(self.n_blocks):
            # Calculate the start index for the current block
            block_start = block * self.n_qubits
            # Apply Ry rotations to each qubit using the corresponding feature in this block
            for q in range(self.n_qubits):
                angle = self.lambda_val * x[block_start + q]
                qml.RY(phi=angle, wires=[q])
            
            # Apply a CNOT ladder to entangle qubits within the block
            # For qubit indices 0 to n_qubits-2, apply CNOT from qubit i to i+1
            for ctrl in range(self.n_qubits - 1):
                qml.CNOT(wires=[ctrl, ctrl + 1])

        # After processing all blocks, add a global entanglement layer.
        # This layer uses fixed CZ gates arranged to connect non-adjacent qubits
        # Example connectivity pattern: pair qubit 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9
        global_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for pair in global_pairs:
            qml.CZ(wires=[pair[0], pair[1]])
