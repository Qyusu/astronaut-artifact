import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class VariableSizeAdaptiveGroupingWithSparseGlobalEntanglement(BaseFeatureMap):
    """
    Variable-Size Adaptive Grouping with Sparse Global Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into adaptively sized blocks. The block sizes are
    determined by an offline mutual information analysis, ensuring that features with high interdependencies
    are grouped together. By default, the input is divided into 8 blocks of 10 features each. Each block
    is encoded on a 10-qubit register (or a subset of these qubits if the block size is smaller) using R_y
    rotations with angles equal to 2π times the normalized feature values, ensuring a fixed, non-trainable
    linear mapping.

    Within each block, local ring entanglement is applied using nearest-neighbor controlled-phase (CZ)
    gates arranged in a cyclic topology to blend intra-block feature information. After processing all
    blocks, a sparse global entanglement layer interconnects a representative qubit from each block.
    The representative for a block is chosen as the (block index modulo block_size) such that it resides
    within the active qubits of that block. The global entanglement is implemented by selecting the
    representative of the first block as a central hub and applying CZ gates between this hub and the
    representatives of the other blocks.

    Overall, the circuit implements the unitary:
        |Φ(x)⟩ = ∏_{b=1}^{B} [ U_ring^(b) ( ⨂_{j=1}^{N_b} R_y(2π · x_{P(b,j)}) ) ] · U_sparse |0⟩,
    where U_sparse denotes the sparse global entanglement connecting block representatives.

    Note: Although the design is conceptually independent of the number of qubits,
    this implementation is configured for a 10-qubit simulator by default and expects the total input
    dimension to match the sum of block sizes (default is 80).
    """

    def __init__(self, n_qubits: int = 10, block_sizes: List[int] = None) -> None:
        """Initialize the Variable-Size Adaptive Grouping with Sparse Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Total number of qubits available. Default is 10.
            block_sizes (List[int], optional): A list specifying the number of features in each adaptive block.
                                               The sum of block_sizes must equal the total number of input features.
                                               Default is [10, 10, 10, 10, 10, 10, 10, 10] (i.e. 8 blocks of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Set default block sizes if not provided
        if block_sizes is None:
            self.block_sizes: List[int] = [10] * 8
        else:
            self.block_sizes = block_sizes
        
        # Ensure that each block size does not exceed the available qubits
        if max(self.block_sizes) > self.n_qubits:
            raise ValueError(f"Each block size must be <= n_qubits (got max(block_sizes) = {max(self.block_sizes)} and n_qubits = {self.n_qubits}).")
        
        # Total number of features expected in the input
        self.total_features: int = sum(self.block_sizes)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variable-Size Adaptive Grouping with Sparse Global Entanglement feature map.
        
        The input vector x is expected to have a shape of (total_features,).
        For each block b (with size N_b):
          1. Each feature in the block is embedded onto a qubit (using the first N_b qubits) by applying an R_y
             rotation with angle 2π * x_{P(b,j)}.
          2. A local ring entanglement is applied on the active qubits of the block via CZ gates between consecutive
             qubits and a closing gate connecting the last and the first qubit.
        After processing all blocks, a sparse global entanglement layer is applied by interconnecting the representative
        qubits from each block. The representative of block b is chosen as (b modulo N_b), ensuring it falls within
        the active qubits of that block. The representative from the first block is used as a central hub to entangle
        with the representatives of the other blocks.
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). For default settings, this is (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        feature_index = 0  # Pointer to traverse the input vector x
        block_representatives = []  # List to store the representative qubit for each block
        
        # Process each adaptive block
        for b, block_size in enumerate(self.block_sizes):
            # Embed features of the current block onto the first 'block_size' qubits
            for j in range(block_size):
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=j)
                feature_index += 1
            
            # Apply local ring entanglement on the active qubits of this block if more than one qubit is used
            if block_size > 1:
                for j in range(block_size - 1):
                    qml.CZ(wires=[j, j + 1])
                # Complete the ring by connecting the last active qubit to the first
                qml.CZ(wires=[block_size - 1, 0])
            
            # Determine the representative qubit for this block
            # Use a round-robin selection if possible, otherwise default to the last active qubit
            representative = b % block_size
            block_representatives.append(representative)
        
        # Apply sparse global entanglement across blocks by interconnecting their representative qubits
        # Use the representative from the first block as the central hub
        central_hub = block_representatives[0]
        for rep in block_representatives[1:]:
            if rep != central_hub:
                qml.CZ(wires=[central_hub, rep])
