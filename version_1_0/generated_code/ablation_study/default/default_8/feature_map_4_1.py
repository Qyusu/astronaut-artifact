import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SlidingOverlapPalindromicFeatureMap(BaseFeatureMap):
    """Sliding Overlap Palindromic Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 15 overlapping blocks using a sliding window
    of size 10 and stride 5. In each block (indexed by b from 0 to 14), the features from index b*5 to b*5+9
    are encoded. For each feature with global index i, the qubit is determined by q = i mod 10.

    Within a block, the encoding is performed in two stages to create a palindromic structure:
      1. The first half of the block (indices b*5 to b*5+4) is encoded in sequential order using fixed rotation
         gates. The rotation angle is computed as θ = 1.2 · π · x_i, and the rotation axis is chosen cyclically
         based on i mod 3, where the mapping is: 0 → RZ, 1 → RX, 2 → RY.
      2. A global entanglement layer is applied, implemented as a ring of CNOT gates connecting qubits 0 through 9.
      3. The second half of the block (indices b*5+5 to b*5+9) is then encoded in reverse order (from b*5+9 down
         to b*5+5) using the same rotation rule.

    The overlapping blocks ensure that features near block boundaries are redundantly encoded, which helps preserve
    crucial information. The overall unitary is given by the sequential application of the block operations:

      U(x) = ∏₍b=0₎^(14) [ (∏ (rotations for second half in reverse order)) · U_ent · (∏ (rotations for first half)) ]

    where the entanglement layer is defined as:
      U_ent = ∏₍q=0₎^(9) CNOT(q, (q+1) mod 10).

    Kernel: K(x, x') = |⟨0| U†(x) U(x') |0⟩|².

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for the rotation angles. Default is 1.2·π.
        block_size (int): Size of each sliding block. Default is 10.
        stride (int): Stride for the sliding window. Default is 5.
        n_blocks (int): Number of overlapping blocks. Default is 15, which fits an 80-dimensional input.
        expected_features (int): Computed expected input dimension (should be 80 by default).
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.2 * np.pi, block_size: int = 10, stride: int = 5, n_blocks: int = 15) -> None:
        """Initialize the Sliding Overlap Palindromic Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            theta_scale (float, optional): Scaling factor for rotation angles (θ = theta_scale · x_i). Default is 1.2·π.
            block_size (int, optional): Size of each sliding block. Default is 10.
            stride (int, optional): Stride for the sliding window. Default is 5.
            n_blocks (int, optional): Number of overlapping blocks. Default is 15.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        self.block_size = block_size
        self.stride = stride
        self.n_blocks = n_blocks
        # Expected total number of features based on sliding window parameters
        self.expected_features = self.block_size + (self.n_blocks - 1) * self.stride

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Sliding Overlap Palindromic Feature Map.
        
        The input vector x is expected to have a dimension equal to 'expected_features' (by default, 80).
        The circuit is built by processing 15 overlapping blocks, where each block b uses features from
            start = b * stride
        to
            end = b * stride + block_size - 1.
        In each block, the first half (indices start to start+4) is encoded forward, then an entanglement layer
        (a ring of CNOT gates) is applied, followed by encoding the second half in reverse order (from start+9 down
        to start+5).

        Args:
            x (np.ndarray): Input feature vector of shape (expected_features,).
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input data must have {self.expected_features} features, but got {x.shape[0]}")
        
        # Define the cyclic sequence of rotation gate operations
        axes = [qml.RZ, qml.RX, qml.RY]
        
        # Process each overlapping block
        for b in range(self.n_blocks):
            block_start = b * self.stride
            block_end = block_start + self.block_size  # block_end is non-inclusive for Python slice, but here we use indices explicitly
            
            # First half: encode features in sequential order (from block_start to block_start + block_size//2 - 1)
            for i in range(block_start, block_start + self.block_size // 2):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                rotation_op = axes[i % 3]
                rotation_op(phi=angle, wires=[qubit])
            
            # Entanglement layer: apply a ring of CNOT gates across all qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Second half: encode features in reverse order (from block_end - 1 down to block_start + block_size//2)
            for i in range(block_end - 1, block_start + self.block_size // 2 - 1, -1):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                rotation_op = axes[i % 3]
                rotation_op(phi=angle, wires=[qubit])
