import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridFixedAdaptiveGroupingWithSimplifiedSparseGlobalEntanglement(BaseFeatureMap):
    """
    Hybrid Fixed-Adaptive Grouping with Simplified Sparse Global Entanglement feature map.

    In this design, the 80 input features are divided into 8 fixed blocks of 10 features each. Within each block,
    an adaptive ordering (determined offline via mutual information analysis) is presumed to be applied to emphasize the
    most relevant intra-block correlations. Each feature is encoded onto a qubit by applying an R_y rotation with an
    angle equal to 2π times the normalized feature value, ensuring a linear, non-trainable mapping.

    After encoding the features of a block on a 10-qubit register, local ring entanglement is performed via
    nearest-neighbor controlled-Z (CZ) gates arranged in a cyclic pattern to thoroughly mix intra-block correlations.
    Finally, a simplified sparse global entanglement layer interconnects representative qubits from each block using
    a simple ring connection. For simplicity, while a fixed representative might be chosen as the fifth qubit in
    each block, here we vary the representative in a deterministic manner to spread the entanglement across different
    wires. In this implementation, the representative for block b is chosen as (4 + b) mod n_qubits.

    The overall unitary implemented is:
        |Φ(x)⟩ = ∏_{b=0}^{7} [ U_global^(b)  U_ring^(b) ( ⨂_{j=1}^{10} R_y(2π * x_{P(b,j)}) ) ] |0⟩
    where the local U_ring^(b) corresponds to the intra-block ring entanglement and U_global^(b) represents the sparse
    global entanglement connecting the block representatives in a ring.

    Note:
      - Although the design is independent of the number of qubits, this implementation is configured for a 10-qubit
        simulator by default.
      - The input is assumed to be 80-dimensional, partitioned into 8 blocks of 10 features each.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10) -> None:
        """Initialize the Hybrid Fixed-Adaptive Grouping with Simplified Sparse Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_blocks (int, optional): Number of blocks to divide the input features. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10. 
                                          (n_blocks * block_size must equal the total number of features, e.g., 80.)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = n_blocks
        self.block_size: int = block_size
        self.total_features: int = self.n_blocks * self.block_size

        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")

        # Ensure that the number of blocks does not exceed the number of qubits for unique representative mapping
        if self.n_blocks > self.n_qubits:
            raise ValueError(f"Number of blocks (n_blocks={self.n_blocks}) cannot exceed the number of qubits (n_qubits={self.n_qubits}).")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Fixed-Adaptive Grouping with Simplified Sparse Global Entanglement feature map.
        
        The input vector x is assumed to have 80 features. It is partitioned into 8 blocks of 10 features each.
        For each block:
          1. Each of the 10 features is embedded onto a qubit via an R_y rotation with angle 2π*x_{P(b,j)}.
          2. A local ring entanglement is applied by connecting qubits in a cyclic pattern using CZ gates.
        After all blocks are processed, a simplified sparse global entanglement layer connects the representative
        qubits from each block in a ring. The representative for block b is chosen as (4 + b) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the representative (global) qubit for each block
        representatives = []
        
        # Process each of the 8 blocks sequentially
        for b in range(self.n_blocks):
            # Embed features of block b using R_y rotations on each qubit (wires 0 to 9)
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=j)

            # Apply local ring entanglement: connect qubits 0-1, 1-2, ..., 8-9, and close the ring (9 to 0)
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select the representative qubit for this block.
            # For simplicity, while one might choose the 5th qubit always, here we offset by the block index to spread the reps.
            rep = (4 + b) % self.n_qubits
            representatives.append(rep)
            
        # Apply simplified sparse global entanglement: connect the representatives in a ring
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        # Complete the ring by connecting the last representative back to the first
        qml.CZ(wires=[representatives[-1], representatives[0]])
