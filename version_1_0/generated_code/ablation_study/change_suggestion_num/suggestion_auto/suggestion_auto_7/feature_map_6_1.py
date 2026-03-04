import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """Linear Normalized Dual-Layer Star Entanglement Map.

    This feature map processes an 80-dimensional input which is split into eight non-overlapping
    blocks of 10 features. For each block l, the circuit computes the block variance and then normalizes
    it by the maximum variance over all blocks. Two layers of single-qubit RY rotations are applied with angles
    scaled by the normalized variance: the first layer uses angles computed as

        αₗ = c₁ * (Var(x^(l)) / maxₖ{Var(x^(k))}) * x

    followed by a preset CNOT ladder for intra-block entanglement, and then a second layer applies
    rotations with angles

        βₗ = c₂ * (Var(x^(l)) / maxₖ{Var(x^(k))}) * x

    After sequentially encoding each block on the fixed 10-qubit register, a final global entanglement
    is applied via a star topology of CZ gates (with qubit 0 as the central qubit) to fuse the encoded information.

    Note: This implementation is intended for a 10-qubit simulator. It assumes that the number of qubits
    equals the block size, i.e. 10.
    
    Args:
        n_qubits (int): Number of qubits (should be 10 for this feature map).
        block_size (int, optional): Number of features per block. Defaults to 10.
        c1 (float, optional): Scaling constant for the first RY layer. Defaults to 1.0.
        c2 (float, optional): Scaling constant for the second RY layer. Defaults to 1.0.
    """
    def __init__(self, n_qubits: int, block_size: int = 10, c1: float = 1.0, c2: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.input_dim: int = 80  # PCA-reduced input dimension

        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")

        self.num_blocks: int = self.input_dim // self.block_size
        # The circuit uses a fixed 10-qubit register, so n_qubits must equal block_size (i.e., 10).
        if self.n_qubits != self.block_size:
            raise ValueError(f"For this feature map, n_qubits ({self.n_qubits}) must equal block_size ({self.block_size}).")

        self.c1: float = c1
        self.c2: float = c2

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Linear Normalized Dual-Layer Star Entanglement Map.

        The 80-dimensional input x is divided into eight blocks of 10 features. For each block:
          1. Compute the variance and normalize it by the maximum variance across all blocks.
          2. Apply a first layer of RY rotations with angles = αₗ * feature_value, where αₗ = c1 * (Var(x^(l)) / max_var).
          3. Apply an optimally scheduled CNOT ladder to entangle the qubits within the block.
          4. Apply a second layer of RY rotations with angles = βₗ * feature_value, where βₗ = c2 * (Var(x^(l)) / max_var).
          5. After all blocks are processed sequentially, apply a global star entanglement using CZ gates
             with qubit 0 as the central qubit interacting with all other qubits.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")
        
        # Compute variances for each block
        block_variances = []
        for blk in range(self.num_blocks):
            start = blk * self.block_size
            end = start + self.block_size
            block = x[start:end]
            block_variances.append(np.var(block))

        # Determine the maximum variance among all blocks for normalization
        max_variance = max(block_variances)
        if max_variance == 0:
            max_variance = 1e-8  # Prevent division by zero in degenerate cases

        # Process each block sequentially
        for blk in range(self.num_blocks):
            start = blk * self.block_size
            end = start + self.block_size
            block = x[start:end]
            block_var = block_variances[blk]

            # Compute scaling factors for the block
            alpha = self.c1 * (block_var / max_variance)
            beta = self.c2 * (block_var / max_variance)

            # First encoding layer: apply RY rotations with angle = alpha * feature_value
            for j in range(self.block_size):
                angle = alpha * block[j]
                qml.RY(phi=angle, wires=[j])

            # Intra-block entanglement: preset optimally scheduled CNOT ladder
            # First stage: CNOT gates on even-indexed qubits
            for j in range(0, self.n_qubits - 1, 2):
                qml.CNOT(wires=[j, j + 1])
            # Second stage: CNOT gates on odd-indexed qubits
            for j in range(1, self.n_qubits - 1, 2):
                qml.CNOT(wires=[j, j + 1])

            # Second encoding layer: apply RY rotations with angle = beta * feature_value
            for j in range(self.block_size):
                angle = beta * block[j]
                qml.RY(phi=angle, wires=[j])
        
        # Global entanglement: apply a star topology of CZ gates with qubit 0 as the central qubit
        for j in range(1, self.n_qubits):
            qml.CZ(wires=[0, j])
