import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """Single-Layer Block Encoding with Global Refinement.

    This feature map segments an 80-dimensional PCA-reduced input into eight non-overlapping blocks of 10 features each.
    For each block, a single layer of RY rotations is applied where the rotation angle is given by
        (variance + epsilon) * x,
    with the variance computed from the block's features and epsilon added for numerical stability.
    Immediately after encoding each block, a preset intra-block CNOT ladder is applied to capture local dependencies.
    After processing all blocks sequentially on the same 10-qubit register, a global entanglement layer is applied
    via a ring of Controlled-Z (CZ) gates to fuse information across blocks.
    Finally, a global refinement is performed by applying a lightweight layer of RY rotations on each qubit.
    The rotation angle for qubit j is computed as gamma_j * f_j(x), where f_j(x) is a simple linear function
    (here, the average of the features corresponding to qubit j across all blocks) of the original input.

    This design is non-trainable and preserves strict linearity while harnessing both local and global correlations.

    Args:
        n_qubits (int): Number of qubits (should be 10 for this design).
        block_size (int, optional): Number of features per block. Default is 10 (80-dimensional input / 8 blocks).
        epsilon (float, optional): Small constant added to variance for numerical stability. Default is 1e-3.
        gamma (np.ndarray, optional): Scaling factors for the global RY rotations. If None, defaults to an array of ones.
    """

    def __init__(self, n_qubits: int, block_size: int = 10, epsilon: float = 1e-3, gamma: Optional[np.ndarray] = None) -> None:
        """Initialize the Single-Layer Block Encoding with Global Refinement feature map.

        Args:
            n_qubits (int): Number of qubits.
            block_size (int, optional): Number of features per block. Defaults to 10.
            epsilon (float, optional): Small constant for numerical stability. Defaults to 1e-3.
            gamma (np.ndarray, optional): Scaling factors for the global RY rotations. If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.input_dim: int = 80

        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")

        self.num_blocks: int = self.input_dim // self.block_size
        if self.num_blocks != 8:
            print(f"Warning: Expected 8 blocks for an 80-dimensional input, got {self.num_blocks} blocks.")

        self.epsilon: float = epsilon
        if gamma is None:
            self.gamma: np.ndarray = np.ones(self.n_qubits)
        else:
            self.gamma: np.ndarray = np.array(gamma)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Single-Layer Block Encoding with Global Refinement feature map.
        
        The operations are executed in the following order:
          1. Partition the 80-dimensional input x into 8 non-overlapping blocks of 10 features each.
          2. For each block:
             a. Compute the variance of the block's features and add epsilon for numerical stability.
             b. Apply a layer of RY rotations on all 10 qubits using angles = (variance + epsilon) * feature_value.
             c. Apply a preset intra-block CNOT ladder to induce local entanglement.
          3. Apply a global entanglement layer: a ring of CZ gates connecting the qubits.
          4. For each qubit, compute a global feature function f_j(x) as the average of the features corresponding to that qubit
             across all blocks, and apply a final RY rotation with angle = gamma_j * f_j(x).
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")
        
        # Process each block sequentially
        for l in range(self.num_blocks):
            start = l * self.block_size
            end = start + self.block_size
            block = x[start:end]
            
            # Compute variance of the block's features and add epsilon
            block_variance: float = np.var(block)
            rotation_scale: float = block_variance + self.epsilon
            
            # Encode block features with a single layer of RY rotations
            for j in range(self.block_size):
                angle = rotation_scale * block[j]
                qml.RY(phi=angle, wires=[j])
            
            # Apply intra-block entanglement via a preset CNOT ladder on the 10 qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
        
        # Apply global entanglement: a ring of CZ gates connecting the qubits
        for i in range(self.n_qubits):
            next_wire = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, next_wire])
        
        # Global refinement: apply a lightweight global RY rotation on each qubit
        # Compute f_j(x) as the average of the features corresponding to qubit j across all blocks
        for j in range(self.n_qubits):
            features_for_qubit = [x[l * self.block_size + j] for l in range(self.num_blocks)]
            f_j = np.mean(features_for_qubit)
            angle = self.gamma[j] * f_j
            qml.RY(phi=angle, wires=[j])
