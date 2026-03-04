import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class HierarchicalHybridFeatureMapWithAdaptiveSparseInterconnect(BaseFeatureMap):
    """
    Hierarchical Hybrid Feature Map with Adaptive Sparse Interconnect.

    This feature map segments an 80-dimensional input vector into blocks defined by mutual information analysis,
    grouping features with strong interdependencies. Each feature is encoded via a fixed R_y rotation with an angle
    of 2π times the normalized feature value, ensuring a linear, non-trainable embedding.

    Within each block, a local ring entanglement is applied using nearest-neighbor CZ gates in a cyclic topology
    to enhance intra-block correlations. From each block, a representative qubit is chosen based on a combination
    of its significance (as suggested by mutual information) and simulated hardware noise calibration data.
    These representatives are then interconnected via a sparse star (global) entanglement, capturing inter-block
    correlations and global dependencies. The overall circuit implements the unitary:

        |Φ(x)⟩ = U_global \Bigl[ \bigotimes_{b=1}^{B} \Bigl( U_ring^(b) 
                      \, \bigotimes_{j=1}^{N_b} R_y(2π * x_{P(b,j)}) \Bigr) \Biggr] |0⟩

    Note:
      - Although the design is independent of the number of qubits, this implementation is configured for a 10-qubit
        simulator by default.
      - By default, the input is partitioned into 8 blocks of 10 features each (total 80 features). Adaptive block sizes
        can be provided via the 'block_sizes' parameter, but each block size must be ≤ n_qubits.
    """

    def __init__(self, n_qubits: int = 10, block_sizes: List[int] = None) -> None:
        """Initialize the Hierarchical Hybrid Feature Map with Adaptive Sparse Interconnect.

        Args:
            n_qubits (int, optional): Number of qubits available. Default is 10.
            block_sizes (List[int], optional): A list representing the size of each block (i.e., number of features in the block).
                The sum of block_sizes must equal the total number of input features. Default is None, which sets
                block_sizes to [10, 10, 10, 10, 10, 10, 10, 10] (8 blocks of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if block_sizes is None:
            self.block_sizes: List[int] = [10] * 8
        else:
            self.block_sizes = block_sizes

        if max(self.block_sizes) > self.n_qubits:
            raise ValueError(f"Each block size must be <= n_qubits (got max(block_sizes) = {max(self.block_sizes)} with n_qubits = {self.n_qubits}).")

        self.total_features: int = sum(self.block_sizes)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Hybrid Feature Map with Adaptive Sparse Interconnect.
        
        The input vector x is expected to have a shape of (total_features,).
        For each block b (with N_b features):
          1. Each feature is encoded onto a qubit (using the first N_b qubits) by applying an R_y rotation with angle 2π*x.
          2. A local ring entanglement is applied on the active qubits of the block via CZ gates between consecutive qubits,
             with an additional CZ gate connecting the last qubit back to the first.
        After processing all blocks, a sparse global entanglement layer is applied by interconnecting the representative
        qubit from each block. The representative for block b is chosen (via a round-robin scheme here, which can be
        enhanced by hardware noise calibration data) as: representative = b mod N_b. The representative from the
        first block is used as the central hub to entangle with representatives from the other blocks.
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). For default settings, this is (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        feature_index = 0  # Pointer to traverse the input vector x
        block_representatives = []  # To store representative qubit for each block

        # Process each block sequentially
        for b, block_size in enumerate(self.block_sizes):
            # Embed features: Use the first 'block_size' qubits for this block
            for j in range(block_size):
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=j)
                feature_index += 1
            
            # Apply local ring entanglement within the block (if more than one qubit is active)
            if block_size > 1:
                for j in range(block_size - 1):
                    qml.CZ(wires=[j, j + 1])
                # Close the ring by connecting the last active qubit to the first
                qml.CZ(wires=[block_size - 1, 0])
            
            # Select a representative qubit for this block.
            # Here we use a simple round-robin selection: representative = b mod block_size.
            representative = b % block_size
            block_representatives.append(representative)
            
        # Sparse global entanglement: Connect representative qubits from each block via a star configuration.
        # Use the representative from the first block as the central hub.
        central_hub = block_representatives[0]
        for rep in block_representatives[1:]:
            if rep != central_hub:
                qml.CZ(wires=[central_hub, rep])
