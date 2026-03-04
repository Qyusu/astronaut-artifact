import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GlobalEntanglementPermutationFeatureMap(BaseFeatureMap):
    """Global Entanglement Permutation Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 blocks, each processed on a 10-qubit register.
    Within each block, 10 features are encoded via RY rotations with angles equal to π times the normalized feature values.
    Two entanglement layers then follow: a cyclic nearest-neighbor CZ layer and a cyclic next-nearest neighbor CZ layer.
    Extended cross-block entanglement connects the last qubit of one block to the first and the penultimate qubit to the second of the next block.
    After processing all blocks, a final global entanglement layer applies CZ gates connecting qubit pairs (1,6), (2,7), (3,8), (4,9), and (5,10) [using 1-indexing] 
    (which correspond to (0,5), (1,6), (2,7), (3,8), and (4,9) in 0-indexing) to reinforce non-local correlations.
    Finally, an optimized SWAP network implements a holistic global permutation—computed offline from a global PCA analysis—to shuffle the qubit order
    across the entire register. This design remains linear and non-trainable while capturing complex global feature relationships.
    
    Note: Although the idea is independent of the number of qubits, this implementation is intended for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Global Entanglement Permutation Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, the expected value is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def _apply_pre_permutation(self) -> None:
        """Apply a fixed block-level pre-encoding permutation to rearrange qubits.

        As a placeholder, a full reversal of the qubit order is used.
        That is, qubit 0 is swapped with qubit n_qubits-1, qubit 1 with qubit n_qubits-2, etc.
        This simulates an offline PCA-determined permutation.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_post_permutation(self) -> None:
        """Apply a fixed block-level post-entanglement permutation to further shuffle qubit positions.

        In this placeholder implementation, pairwise SWAP operations are applied:
          - Swap qubit 0 with qubit 1
          - Swap qubit 2 with qubit 3
          - etc.
        This mimics a secondary PCA-based reordering computed offline.
        """
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])

    def _apply_extended_cross_block_entanglement(self, block: int, num_blocks: int) -> None:
        """Apply extended cross-block CZ entanglement between successive blocks.

        For each block (except the final one), connect the last qubit with the first qubit and the penultimate qubit with the second qubit
        of the subsequent block. In 0-indexing, these correspond to wires [n_qubits-1, 0] and [n_qubits-2, 1].

        Args:
            block (int): Current block index.
            num_blocks (int): Total number of blocks.
        """
        if block < num_blocks - 1:
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

    def _apply_global_entanglement(self) -> None:
        """Apply a final global entanglement layer.

        This layer applies CZ gates on a fixed set of non-adjacent qubit pairs to enforce non-local correlations.
        Here, the pairs are chosen to be (1,6), (2,7), (3,8), (4,9), and (5,10) in 1-indexing, which correspond to
        (0,5), (1,6), (2,7), (3,8), and (4,9) in 0-indexing.
        """
        global_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for pair in global_pairs:
            qml.CZ(wires=list(pair))

    def _apply_global_permutation(self) -> None:
        """Apply a holistic global permutation using an optimized SWAP network.

        This function implements a fixed SWAP network to reorder qubits across the entire register.
        In this placeholder, a two-round SWAP network is used:
          - First round: Pairwise SWAP on adjacent qubits: (0,1), (2,3), (4,5), (6,7), (8,9)
          - Second round: SWAP pairs: (1,2), (3,4), (5,6), (7,8)
        """
        # First round of SWAPs
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])
        # Second round of SWAPs
        for i in range(1, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Global Entanglement Permutation Feature Map.

        The 80-dimensional input vector x is partitioned into 8 blocks (each of size 10).
        For each block, the following operations are performed in sequence:
          1. Block-level pre-encoding permutation using a fixed SWAP network.
          2. Feature encoding: Each of the 10 features in the block is encoded via an RY rotation with angle = π * feature_value.
          3. Cyclic nearest-neighbor CZ entanglement: CZ gates applied between each qubit and its neighbor (with wrap-around).
          4. Cyclic next-nearest neighbor CZ entanglement: CZ gates applied between each qubit and its next-neighbor (2 ahead, with wrap-around).
          5. Extended cross-block entanglement: For all but the final block, connect the last qubit with the first and the penultimate qubit with the second
             qubit of the subsequent block.
          6. Block-level post-entanglement permutation using a fixed SWAP network.
        After processing all blocks, the circuit applies:
          7. A global entanglement layer applying CZ gates on non-adjacent qubits: (1,6), (2,7), (3,8), (4,9), and (5,10) in 1-indexing.
          8. A final holistic global permutation via an optimized SWAP network to shuffle the qubit order.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each element must be normalized in [0, 1].
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # Expected to be 8 for an 80-dimensional input with 10 qubits per block

        for block in range(num_blocks):
            start_index: int = block * self.n_qubits

            # 1. Block-level pre-encoding permutation
            self._apply_pre_permutation()

            # 2. Feature encoding: Apply RY rotations with angle = π * (feature value) for each qubit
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

            # 5. Extended cross-block entanglement (if not the final block)
            self._apply_extended_cross_block_entanglement(block, num_blocks)

            # 6. Block-level post-entanglement permutation
            self._apply_post_permutation()

        # 7. Global entanglement layer: Apply fixed CZ gates across non-adjacent qubit pairs
        self._apply_global_entanglement()

        # 8. Final holistic global permutation via an optimized SWAP network
        self._apply_global_permutation()

        # Note: No measurement operations are included as this circuit acts as a quantum kernel feature map.
