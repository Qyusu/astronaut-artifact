import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Dynamic Ordering Dual-Layer Map with Complete Graph Global Entanglement.

    This feature map divides an 80-dimensional input into eight blocks of 10 features each. For each block l,
    the variance Var(x^(l)) is computed. The maximum variance across blocks, V_max, is determined for normalization.
    The first layer applies RY rotations with angles computed as

        αₗ = c₁ * (Var(x^(l)) / V_max)

    followed by an intra‑block entanglement implemented via a preset CNOT ladder. A second layer applies
    RY rotations with angles

        βₗ = c₂ * (Var(x^(l)) / V_max)

    Furthermore, a fixed permutation ordering (provided via offline discriminative analysis) is used to decide
    the order in which blocks are processed. Finally, global entanglement is achieved by applying CZ gates in
    a complete graph between every pair of qubits.

    Note: This implementation is designed for a 10‑qubit setup, with each block acting on all 10 qubits.

    Args:
        n_qubits (int): Number of qubits; should equal the block size (default 10).
        block_size (int, optional): Number of features per block. Defaults to 10 (since 80-dimensional input / 8 blocks).
        c1 (float, optional): Scaling constant for the first RY layer. Defaults to 1.0.
        c2 (float, optional): Scaling constant for the second RY layer. Defaults to 1.0.
        perm_order (Optional[List[int]], optional): Fixed permutation ordering of block indices based on discriminative power.
            If not provided, defaults to natural order [0, 1, ..., 7].
    """
    def __init__(self, n_qubits: int, block_size: int = 10, c1: float = 1.0, c2: float = 1.0, 
                 perm_order: Optional[List[int]] = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.input_dim: int = 80

        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")

        self.num_blocks: int = self.input_dim // self.block_size
        # For this design, each block is applied to all qubits. Therefore, it is expected that n_qubits equals block_size.
        if self.n_qubits != self.block_size:
            raise ValueError(f"For this feature map, n_qubits ({self.n_qubits}) must equal block_size ({self.block_size}).")

        # Set the fixed permutation order based on discriminative power
        if perm_order is None:
            self.perm_order: List[int] = list(range(self.num_blocks))
        else:
            if sorted(perm_order) != list(range(self.num_blocks)):
                raise ValueError(f"perm_order must be a permutation of 0 to {self.num_blocks - 1}.")
            self.perm_order: List[int] = perm_order

        self.c1: float = c1
        self.c2: float = c2

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dynamic Ordering Dual-Layer Map with Complete Graph Global Entanglement.
        
        The circuit is constructed as follows:
          1. The 80-dimensional input is split into eight blocks of 10 features.
          2. Compute the variance for each block and determine V_max (the maximum across blocks).
          3. For each block (processed in the fixed permutation order provided):
             a. Compute scaling factors: αₗ = c₁ * (Var(x^(l)) / V_max) and βₗ = c₂ * (Var(x^(l)) / V_max).
             b. First RY layer: Apply RY rotations on all qubits with angles = αₗ * feature_value.
             c. Intra-block entanglement: Apply a preset CNOT ladder to entangle the qubits within the block.
             d. Second RY layer: Apply RY rotations on all qubits with angles = βₗ * feature_value.
          4. Global entanglement: Apply CZ gates between every pair of qubits to form a complete graph.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")
        
        # Precompute the variance for each block
        block_variances: List[float] = []
        for i in range(self.num_blocks):
            start: int = i * self.block_size
            end: int = start + self.block_size
            block: np.ndarray = x[start:end]
            block_variances.append(np.var(block))

        # Determine the maximum variance across blocks for normalization
        V_max: float = max(block_variances)
        if V_max == 0:
            V_max = 1e-8  # avoid division by zero if variances are all zero
        
        # Process each block in the fixed permutation order
        for block_idx in self.perm_order:
            start = block_idx * self.block_size
            end = start + self.block_size
            block = x[start:end]
            block_var: float = block_variances[block_idx]

            # Compute scaling factors for the block
            alpha = self.c1 * (block_var / V_max)
            beta = self.c2 * (block_var / V_max)
            
            # First encoding layer: apply RY rotations with angle = alpha * feature_value
            for j in range(self.block_size):
                angle = alpha * block[j]
                qml.RY(phi=angle, wires=[j])
            
            # Intra-block entanglement: preset CNOT ladder
            # First, connect even-indexed qubits to their next neighbors
            for j in [0, 2, 4, 6, 8]:
                if j + 1 < self.block_size:
                    qml.CNOT(wires=[j, j + 1])
            # Then, connect odd-indexed qubits to their next neighbors
            for j in [1, 3, 5, 7]:
                if j + 1 < self.block_size:
                    qml.CNOT(wires=[j, j + 1])
            
            # Second encoding layer: apply RY rotations with angle = beta * feature_value
            for j in range(self.block_size):
                angle = beta * block[j]
                qml.RY(phi=angle, wires=[j])
        
        # Global entanglement: apply CZ gates between every pair of qubits (complete graph)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
