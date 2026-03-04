import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PCAGuidedGlobalMixerFeatureMap(BaseFeatureMap):
    """PCA-Guided Global Mixer Feature Map.

    This feature map embeds an 80-dimensional input (obtained through PCA reduction) by partitioning
    it into 8 blocks corresponding to a 10-qubit subregister. Within each block, features are encoded
    using RY rotations with angles equal to π times the normalized feature value. Two intra-block
    entanglement layers are applied: one that cyclically entangles nearest-neighbor qubits and
    another that entangles next-nearest neighbors. Fixed inter-qubit connections (CZ_{10,1} and CZ_{9,2})
    are applied, followed by additional extra cross-block entanglement (X_extra) to further enhance
    correlations, for example by connecting the third qubit of one block to the second qubit of the next.
    After processing all blocks, a set of global CZ operations (based on a PCA-derived optimal pairing,
    G_opt) is applied, and finally a holistic global permutation (P_global) shuffles the entire register
    to improve inter-feature mixing. The circuit is non-trainable and intended for execution on a 10-qubit
    simulator.
    
    Note: Although the design is conceptually independent of the number of qubits, this implementation
    targets a 10-qubit system (i.e., each block encodes 10 features and there are 8 blocks for an 80-dimensional
    input).
    """
    
    def __init__(self, n_qubits: int, global_pairs: list = None) -> None:
        """Initialize the PCA-Guided Global Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits in the simulator (expected to be 10).
            global_pairs (list, optional): List of qubit pairs for global entanglement (G_opt).
                Each pair should be a tuple of two qubit indices. If None, a default set is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Default global pairs (G_opt) derived from global PCA correlations with thresholding
        if global_pairs is None:
            # Default pairs in 0-indexing corresponding to (1,7), (2,8), (3,9), (4,10) in 1-indexing
            self.global_pairs = [(0, 6), (1, 7), (2, 8), (3, 9)]
        else:
            self.global_pairs = global_pairs
        
        # Extra fixed cross-block entanglement connection (X_extra):
        # For example, connecting the third qubit (index 2) of one block to the second qubit (index 1) of the next block
        self.extra_connection = (2, 1)

    def _apply_pre_permutation(self) -> None:
        """Apply a block-level pre-encoding permutation.

        This permutation, inspired by local PCA correlations, reorders the qubits prior to feature encoding.
        Here, as a placeholder, the qubit order is reversed using a series of SWAP gates.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_post_permutation(self) -> None:
        """Apply a block-level post-entanglement permutation.

        This permutation further shuffles the qubits following intra-block entanglement.
        As a placeholder, pairwise SWAP operations are applied (e.g., swapping qubits 0 and 1, 2 and 3, etc.).
        """
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])

    def _apply_extra_cross_block_entanglement(self, block: int, num_blocks: int) -> None:
        """Apply additional fixed cross-block entanglement (X_extra) based on PCA analysis.

        For each block (except the last), an extra CZ gate is applied to connect a specific pair of qubits,
        for example connecting the third qubit (index 2) of the current block with the second qubit (index 1)
        to enhance cross-block correlations.

        Args:
            block (int): Current block index.
            num_blocks (int): Total number of blocks.
        """
        if block < num_blocks - 1:
            qml.CZ(wires=[self.extra_connection[0], self.extra_connection[1]])

    def _apply_global_permutation(self) -> None:
        """Apply a holistic global permutation over the entire qubit register (P_global).

        This permutation, refined from a global PCA over all features and accounting for hardware
        connectivity constraints, shuffles the qubits to further mix the encoded information.
        Here, as a placeholder, a cyclic shift is implemented via a series of SWAP gates.
        """
        # Perform a cyclic shift: swap qubit 0 with 1, then 1 with 2, etc., to finally shift the first qubit to the end.
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the PCA-Guided Global Mixer Feature Map.

        The 80-dimensional input vector x is partitioned into 8 blocks (each of size 10) corresponding to the
        10-qubit subregister. For each block, the following operations are applied in sequence:
          1. Block-level pre-encoding permutation (P_pre) to reorder qubits based on local PCA.
          2. Feature encoding: Each of the 10 features is embedded via an RY rotation with angle = π * feature value.
          3. First entanglement layer: Cyclic nearest-neighbor CZ gates connecting qubit i to i+1 (with wrap-around).
          4. Second entanglement layer: Cyclic next-nearest neighbor CZ gates connecting qubit i to i+2 (with wrap-around).
          5. Fixed cross-block entanglement: CZ gates connecting qubits [n_qubits-1, 0] and [n_qubits-2, 1] (i.e., CZ_{10,1} and CZ_{9,2}).
          6. Additional extra cross-block entanglement (X_extra) to connect specific boundary qubits (e.g., qubit 2 to qubit 1)
             if the block is not the last.
          7. Block-level post-entanglement permutation (P_post) to further mix qubit states.
        After processing all blocks, the circuit applies the following global operations:
          8. Global entanglement: CZ gates are applied on qubit pairs defined in G_opt (global_pairs),
             which are selected based on global PCA correlations with enforced thresholding.
          9. Global permutation (P_global) shuffles the entire qubit register via a cyclic shift.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each component should be normalized to [0.0, 1.0].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # Expected to be 8 for an 80-dimensional input with 10 qubits per block

        # Process each block sequentially
        for block in range(num_blocks):
            start_index: int = block * self.n_qubits

            # 1. Apply block-level pre-encoding permutation (P_pre)
            self._apply_pre_permutation()

            # 2. Feature encoding with RY rotations: angle = π * (feature value)
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])

            # 3. First entanglement layer: Cyclic nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # 4. Second entanglement layer: Cyclic next-nearest neighbor CZ gates
            for i in range(self.n_qubits):
                next2_i: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_i])

            # 5. Fixed cross-block entanglement: CZ_{10,1} and CZ_{9,2}
            qml.CZ(wires=[self.n_qubits - 1, 0])  # CZ_{10,1}: connects last qubit with first
            qml.CZ(wires=[self.n_qubits - 2, 1])  # CZ_{9,2}: connects second-last qubit with second qubit

            # 6. Additional extra fixed cross-block entanglement (X_extra)
            self._apply_extra_cross_block_entanglement(block, num_blocks)

            # 7. Apply block-level post-entanglement permutation (P_post)
            self._apply_post_permutation()

        # 8. Global entanglement: Apply CZ gates on qubit pairs defined in G_opt (global_pairs)
        for pair in self.global_pairs:
            qml.CZ(wires=list(pair))

        # 9. Apply the holistic global permutation (P_global) over the entire qubit register
        self._apply_global_permutation()

        # Note: No measurement operations are included, as this circuit is used for feature mapping in a quantum kernel.