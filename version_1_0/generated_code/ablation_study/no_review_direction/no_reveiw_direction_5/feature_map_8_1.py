import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedThresholdIntermediateGlobalMixerFeatureMap(BaseFeatureMap):
    """Refined Threshold Intermediate Global Mixer Feature Map.

    This feature map encodes an 80-dimensional input (obtained via PCA) by partitioning it into 8 blocks of 10 features each.
    Within each block, features are embedded using RY rotations with angles π·x, followed by two layers of cyclic CZ gates:
      - first, nearest-neighbor entanglement,
      - second, next-nearest-neighbor entanglement,
    and additional fixed CZ connections between boundary and near-boundary qubits.
    After the block-level operations, a sequence of global operations is executed:
      1. A first global permutation operator (P_global1) implemented via a hardware-optimized SWAP network.
      2. An intermediate global entanglement layer (E_int) that applies CZ gates over selected qubit pairs.
      3. A refined extra entanglement layer (E_extra^(T)) that selectively applies CZ gates only on those qubit pairs whose PCA correlation exceeds a robust threshold T.
      4. A second global permutation operator (P_global2) that further redistributes the qubits.
    These fixed operations ensure low-depth circuits conducive for QSVM classification on NISQ devices.
    """

    def __init__(self,
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm2: list = None,
                 int_global_pairs: list = None,
                 extra_global_pairs_T: list = None,
                 threshold: float = 0.5) -> None:
        """Initialize the Refined Threshold Intermediate Global Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits in a block (for this design, 10).
            global_perm1 (list, optional): List of qubit pairs (tuples) for the first global permutation (P_global1).
                Defaults to a hardware-friendly swap pattern.
            global_perm2 (list, optional): List of qubit pairs (tuples) for the second global permutation (P_global2).
                Defaults to a reversal swap pattern.
            int_global_pairs (list, optional): List of qubit pairs (tuples) for the intermediate global entanglement layer (E_int).
                Defaults to a predetermined set for 10 qubits.
            extra_global_pairs_T (list, optional): List of qubit pairs (tuples) for the refined extra entanglement layer (E_extra^(T)),
                representing pairs with PCA correlation above threshold T. Defaults to a preset list.
            threshold (float, optional): Robust correlation threshold T. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.threshold: float = threshold

        # Default first global permutation: a hardware aware swap network (example for 10 qubits)
        if global_perm1 is None:
            # Example: swap qubits (0,5), (1,6), (2,7), (3,8), (4,9)
            self.global_perm1 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.global_perm1 = global_perm1

        # Default second global permutation: reverse qubit order
        if global_perm2 is None:
            self.global_perm2 = []
            for i in range(self.n_qubits // 2):
                self.global_perm2.append((i, self.n_qubits - 1 - i))
        else:
            self.global_perm2 = global_perm2

        # Default intermediate global entanglement layer (E_int): fixed CZ pairs for 10 qubits
        if int_global_pairs is None:
            # Example: connect qubits with a gap of 2
            self.int_global_pairs = [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8), (7, 9)]
        else:
            self.int_global_pairs = int_global_pairs

        # Default refined extra entanglement layer (E_extra^(T)):
        if extra_global_pairs_T is None:
            # Example: selected pairs with robust PCA correlations (these are predetermined offline)
            self.extra_global_pairs_T = [(0, 4), (1, 5), (2, 6), (3, 7), (4, 8), (5, 9)]
        else:
            self.extra_global_pairs_T = extra_global_pairs_T

    def _apply_block_pre_permutation(self) -> None:
        """Apply a fixed pre-encoding permutation (P_pre) within the block.

        This permutation reorders the qubits to enhance local mixing. Here, a simple symmetric SWAP network is used.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a fixed post-encoding permutation (P_post) within the block.

        This further shuffles qubit states; in this implementation, adjacent qubits are swapped.
        """
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation operator (P_global1) on the entire qubit register.

        Implements a hardware-friendly SWAP network based on preset qubit pairings.
        """
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_intermediate_entanglement(self) -> None:
        """Apply the intermediate global entanglement layer (E_int) on the entire qubit register.

        This layer applies CZ gates on predetermined qubit pairs to homogenize qubit states globally.
        """
        for pair in self.int_global_pairs:
            qml.CZ(wires=list(pair))

    def _apply_extra_global_entanglement(self) -> None:
        """Apply the refined extra entanglement layer (E_extra^(T)) on the entire qubit register.

        This layer selectively applies CZ gates on qubit pairs that have PCA correlations exceeding the robust threshold T.
        The pair selection is performed offline and provided via extra_global_pairs_T.
        """
        for pair in self.extra_global_pairs_T:
            qml.CZ(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the second global permutation operator (P_global2) on the entire qubit register.

        This further shuffles the qubit states, typically implemented as a reversal of qubit order.
        """
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Refined Threshold Intermediate Global Mixer Feature Map.

        The input vector x (80-dimensional, with values in [0.0, 1.0]) is partitioned into 8 blocks (each with 10 features).
        For each block, the following operations are performed in sequence:
          1. Block-level pre-encoding permutation (P_pre).
          2. Feature encoding: each feature is encoded via an RY rotation with angle = π * (feature value).
          3. First intra-block entanglement: cyclic CZ gates connecting nearest-neighbors.
          4. Second intra-block entanglement: cyclic CZ gates connecting next-nearest-neighbors.
          5. Additional fixed intra-block entanglement: CZ gates coupling boundary and near-boundary qubits.
          6. Block-level post-encoding permutation (P_post).
        After processing all blocks, the following global operations are applied in sequence:
          a. First global permutation operator (P_global1).
          b. Intermediate global entanglement layer (E_int).
          c. Refined extra entanglement layer (E_extra^(T)).
          d. Second global permutation operator (P_global2).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # For an 80-dimensional input with 10 features per block, num_blocks = 8

        for block in range(num_blocks):
            start_index: int = block * self.n_qubits

            # 1. Apply block-level pre-encoding permutation (P_pre)
            self._apply_block_pre_permutation()

            # 2. Feature encoding: encode each feature as an RY rotation with angle = π * feature_value
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])

            # 3. First intra-block entanglement: cyclic CZ gates (nearest-neighbor)
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])

            # 4. Second intra-block entanglement: cyclic CZ gates (next-nearest-neighbor)
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])

            # 5. Additional fixed intra-block entanglement: deterministic connections between boundary qubits
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

            # 6. Apply block-level post-encoding permutation (P_post)
            self._apply_block_post_permutation()

        # Global operations across the full qubit register
        # a. Apply first global permutation operator (P_global1)
        self._apply_global_permutation1()

        # b. Apply intermediate global entanglement layer (E_int)
        self._apply_intermediate_entanglement()

        # c. Apply refined extra entanglement layer (E_extra^(T))
        self._apply_extra_global_entanglement()

        # d. Apply second global permutation operator (P_global2)
        self._apply_global_permutation2()

        # Note: The circuit is built entirely from unitary operations; no measurement operations are included.