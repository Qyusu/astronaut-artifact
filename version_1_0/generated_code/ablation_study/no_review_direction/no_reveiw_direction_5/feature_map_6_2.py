import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptivePCACrossBlockAndGlobalMixerFeatureMap(BaseFeatureMap):
    """Adaptive PCA Cross-Block and Global Mixer Feature Map.

    This feature map encodes an 80-dimensional input (obtained via PCA) by partitioning it into 8 blocks,
    each corresponding to a 10-qubit register. For each block, 10 PCA features are embedded via RY rotations
    scaled by π, ensuring a linear and lossless embedding. Two sequential intra-block entanglement layers are
    applied: the first uses cyclic nearest-neighbor CZ gates and the second employs cyclic next-nearest-neighbor
    CZ gates. Fixed cross-block entanglement links (CZ between designated qubits) and additional adaptive
    cross-block couplings (X_add) are introduced based on refined PCA analysis. At the global level, qubit pairs
    are adaptively selected (G'_PCA) to entangle the most interdependent features, and finally a holistic global
    permutation (P^(h)_global) shuffles the qubit register to enhance inter-block mixing. This non-trainable
    circuit is designed with hardware-awareness in mind and is intended for execution on a 10-qubit simulator.
    """
    
    def __init__(self, n_qubits: int, adaptive_global_pairs: list = None) -> None:
        """Initialize the Adaptive PCA Cross-Block and Global Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            adaptive_global_pairs (list, optional): List of qubit pairs (tuples) defining adaptive global entanglement (G'_PCA).
                If None, a default set is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Set default adaptive global pairs (G'_PCA) if not provided
        if adaptive_global_pairs is None:
            # Default pairs (0-indexed) for a 10-qubit system
            self.adaptive_global_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.adaptive_global_pairs = adaptive_global_pairs
    
    def _apply_pre_permutation(self) -> None:
        """Apply a block-level pre-encoding permutation (P_pre).

        As a placeholder, this permutation reorders the qubits by reversing their order using SWAP gates.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])
    
    def _apply_post_permutation(self) -> None:
        """Apply a block-level post-entanglement permutation (P_post).

        As a placeholder, this permutation is implemented via pairwise SWAP operations.
        """
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])
    
    def _apply_additional_cross_block_entanglement(self, block: int, num_blocks: int) -> None:
        """Apply additional fixed cross-block entanglement (X_add) based on PCA analysis.

        For every block except the last, an extra CZ gate is applied between designated qubits to
        reinforce cross-block correlations. Here, as a placeholder, a CZ gate is applied between qubit index 3
        and qubit index 1.

        Args:
            block (int): Index of the current block.
            num_blocks (int): Total number of blocks.
        """
        if block < num_blocks - 1:
            qml.CZ(wires=[3, 1])
    
    def _apply_holistic_global_permutation(self) -> None:
        """Apply the holistic global permutation operator (P^(h)_global).

        As a placeholder, this permutation shuffles the entire qubit register via a cyclic shift implemented
        using a series of SWAP gates.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])
    
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive PCA Cross-Block and Global Mixer Feature Map.

        The 80-dimensional input vector x is partitioned into 8 blocks (each of size 10). For each block, the
        following operations are applied in sequence:
          1. Block-level pre-encoding permutation (P_pre) to reorder qubits.
          2. Feature encoding: Each of the 10 features is embedded via an RY rotation with angle = π * feature value.
          3. First entanglement layer: Cyclic nearest-neighbor CZ gates with wrap-around.
          4. Second entanglement layer: Cyclic next-nearest-neighbor CZ gates with wrap-around.
          5. Fixed cross-block entanglement: CZ gates connecting the last qubit with the first and the
             second-last qubit with the second (i.e., CZ_{10,1} and CZ_{9,2}).
          6. Additional cross-block entanglement (X_add): An extra CZ gate applied between designated qubits to
             bolster cross-block mixing.
          7. Block-level post-entanglement permutation (P_post) to further mix qubit states within the block.
        After processing all blocks, the following global operations are applied:
          8. Global entanglement: CZ gates on qubit pairs defined in adaptive_global_pairs (G'_PCA),
             adaptively selected based on PCA correlations.
          9. Holistic global permutation (P^(h)_global) to shuffle qubit states across the entire register.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each element should be normalized to [0.0, 1.0].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")
        
        num_blocks: int = num_features // self.n_qubits  # For an 80-dimensional input with 10 features per block, num_blocks = 8
        
        for block in range(num_blocks):
            start_index: int = block * self.n_qubits
            
            # 1. Apply block-level pre-encoding permutation (P_pre)
            self._apply_pre_permutation()
            
            # 2. Feature encoding: Apply RY rotations with angle = π * feature value
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])
            
            # 3. First entanglement layer: Cyclic nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])
            
            # 4. Second entanglement layer: Cyclic next-nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])
            
            # 5. Fixed cross-block entanglement: CZ_{10,1} and CZ_{9,2}
            qml.CZ(wires=[self.n_qubits - 1, 0])  # Connect last qubit with first
            qml.CZ(wires=[self.n_qubits - 2, 1])  # Connect second-last qubit with second
            
            # 6. Additional cross-block entanglement (X_add)
            self._apply_additional_cross_block_entanglement(block, num_blocks)
            
            # 7. Apply block-level post-entanglement permutation (P_post)
            self._apply_post_permutation()
        
        # 8. Global entanglement: Apply adaptive CZ gates on qubit pairs defined in G'_PCA
        for pair in self.adaptive_global_pairs:
            qml.CZ(wires=list(pair))
        
        # 9. Apply the holistic global permutation (P^(h)_global) over the entire qubit register
        self._apply_holistic_global_permutation()

        # Note: No measurement operations are included as this circuit is used solely for feature mapping.