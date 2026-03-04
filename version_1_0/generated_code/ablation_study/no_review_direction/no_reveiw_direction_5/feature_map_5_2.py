import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HolisticGlobalMixerFeatureMap(BaseFeatureMap):
    """Holistic Global Mixer Feature Map.

    This feature map processes an 80-dimensional PCA-reduced input in 8 sequential blocks on a 10-qubit register.
    In each block, a fixed pre-encoding permutation (derived from local PCA correlations) reorders the qubits,
    and 10 features are encoded via RY rotations with angles given by π times the corresponding feature value.
    Dual entanglement layers (a cyclic nearest-neighbor CZ layer and a cyclic next-nearest neighbor CZ layer),
    along with extended cross-block entanglement connecting boundary qubits with their near-boundary neighbors,
    build robust intra- and inter-block correlations. After block-level operations, a single comprehensive global
    permutation (derived from a global PCA over the full feature set) is applied over the entire qubit register.
    Finally, a global entanglement layer applies fixed CZ gates connecting qubit pairs (1,7), (2,8), (3,9), and (4,10)
    (in 1-indexing) to consolidate global correlations and enhance kernel expressivity.

    Note: Although the design is independent of the number of qubits, this implementation is intended for a 10-qubit simulator.
    """
    
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Holistic Global Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, the expected value is 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def _apply_pre_permutation(self) -> None:
        """Apply a fixed block-level pre-encoding permutation.

        This permutation, derived from local PCA correlations, reorders qubits before feature encoding.
        Here, as a placeholder, we reverse the qubit order using a series of SWAP gates.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_post_permutation(self) -> None:
        """Apply a fixed block-level post-entanglement permutation.

        This permutation serves to further mix the qubit states following entanglement.
        As a placeholder, pairwise SWAP operations are performed (e.g., swapping qubits 0 and 1, 2 and 3, etc.).
        """
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])

    def _apply_extended_cross_block_entanglement(self, block: int, num_blocks: int) -> None:
        """Apply extended cross-block entanglement between sequential blocks.

        For each block (except the final one), the last qubit is entangled with the first qubit
        and the penultimate qubit with the second qubit of the subsequent block.

        Args:
            block (int): Current block index.
            num_blocks (int): Total number of blocks.
        """
        if block < num_blocks - 1:
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

    def _apply_global_permutation(self) -> None:
        """Apply a holistic global permutation over the entire qubit register.

        This permutation, derived from a global PCA over the full feature set, reorders qubits
        to enhance global correlations. Here we implement a simple two-round SWAP network as a placeholder.
        """
        # First round: Pairwise adjacent swaps
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])
        # Second round: Swap adjacent pairs in the odd indices
        for i in range(1, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_final_global_entanglement(self) -> None:
        """Apply the final global entanglement layer.

        This layer applies CZ gates on a fixed set of non-adjacent qubit pairs to consolidate global correlations.
        The specified pairs (in 1-indexing) are (1,7), (2,8), (3,9), and (4,10), which correspond to (0,6), (1,7),
        (2,8), and (3,9) in 0-indexing.
        """
        global_pairs = [(0, 6), (1, 7), (2, 8), (3, 9)]
        for pair in global_pairs:
            qml.CZ(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Holistic Global Mixer Feature Map.

        The 80-dimensional input vector x is partitioned into 8 blocks (each of size 10).
        For each block, the following operations are performed in sequence:
          1. Block-level pre-encoding permutation (P_pre): reorders qubits via a fixed SWAP network.
          2. Feature encoding: Each of the 10 features in the block is encoded via an RY rotation with angle = π * feature value.
          3. First entanglement layer: Cyclic nearest-neighbor CZ gates (connecting qubit i to i+1 with wrap-around).
          4. Second entanglement layer: Cyclic next-nearest neighbor CZ gates (connecting qubit i to i+2 with wrap-around).
          5. Extended cross-block entanglement: For all but the final block, entangle the last qubit with the first and the
             penultimate qubit with the second qubit of the subsequent block.
          6. Block-level post-entanglement permutation (P_post): further shuffles qubit positions.
        After processing all blocks, the circuit applies:
          7. A comprehensive global permutation (P_global) over the entire register, reordering qubits based on a global PCA.
          8. A final global entanglement layer applying CZ gates on non-adjacent qubit pairs (1,7), (2,8), (3,9), (4,10)
             (in 1-indexing) to consolidate global correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each element should be normalized to [0.0, 1.0].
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

        # 7. Apply a comprehensive global permutation over the entire qubit register
        self._apply_global_permutation()

        # 8. Apply the final global entanglement layer with fixed CZ gates
        self._apply_final_global_entanglement()

        # Note: Measurement operations are not included, as this circuit serves as a non-trainable quantum kernel feature map.
