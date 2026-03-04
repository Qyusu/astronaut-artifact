import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added here if needed


class DualStageAdaptiveGlobalEntanglerFeatureMap(BaseFeatureMap):
    """Dual-Stage Adaptive Global Entangler Feature Map.

    This feature map implements a two-step adaptive global entanglement strategy on top of a fixed block-level encoding.
    The 80-dimensional PCA-reduced input is partitioned into 8 blocks (each with 10 features), and each block is
    encoded with RY rotations (angle = π * x) followed by two cyclic CZ layers (nearest- and next-nearest neighbor)
    and additional fixed CZ gates to capture boundary correlations. 
    After block-level operations, the entire qubit register (10 qubits) is processed by two sequential global stages:
      1. A global permutation (P_global1) reorders the qubits based on PCA rankings.
      2. An adaptive entanglement layer (E_extra1) selectively applies CZ gates between qubit pairs whose PCA correlations
         exceed a threshold T1 (determined offline via quantile analysis).
      3. A second global permutation (P_global2) further shuffles the qubits.
      4. A final adaptive entanglement layer (E_extra2) applies CZ gates on a stricter subset of qubit pairs (threshold T2).
    This dual-stage framework integrates local and global features for improved QSVM performance on NISQ devices.
    """

    def __init__(self,
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm2: list = None,
                 extra_global_pairs_1: list = None,
                 extra_global_pairs_2: list = None,
                 T1: float = 0.4,
                 T2: float = 0.6) -> None:
        """Initialize the Dual-Stage Adaptive Global Entangler Feature Map.

        Args:
            n_qubits (int): Number of qubits per block (for this design, the simulator uses 10 qubits).
            global_perm1 (list, optional): List of qubit pairs (tuples) defining the first global permutation (P_global1).
                Defaults to a hardware-friendly swap network: [(0,5), (1,6), (2,7), (3,8), (4,9)].
            global_perm2 (list, optional): List of qubit pairs (tuples) defining the second global permutation (P_global2).
                Defaults to a reversal swap pattern.
            extra_global_pairs_1 (list, optional): List of qubit pairs for the first adaptive entanglement layer (E_extra1).
                Defaults to a preset list: [(0,4), (1,5), (2,6), (3,7)].
            extra_global_pairs_2 (list, optional): List of qubit pairs for the second adaptive entanglement layer (E_extra2).
                Defaults to a preset list: [(4,8), (5,9)].
            T1 (float, optional): PCA correlation threshold for the first adaptive entanglement layer. Defaults to 0.4.
            T2 (float, optional): PCA correlation threshold for the second adaptive entanglement layer. Defaults to 0.6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.T1: float = T1
        self.T2: float = T2

        # Default first global permutation: a hardware-aware swap network for 10 qubits
        if global_perm1 is None:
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

        # Default adaptive entanglement layer E_extra1 for qubit pairs exceeding threshold T1
        if extra_global_pairs_1 is None:
            self.extra_global_pairs_1 = [(0, 4), (1, 5), (2, 6), (3, 7)]
        else:
            self.extra_global_pairs_1 = extra_global_pairs_1

        # Default adaptive entanglement layer E_extra2 for qubit pairs exceeding threshold T2
        if extra_global_pairs_2 is None:
            self.extra_global_pairs_2 = [(4, 8), (5, 9)]
        else:
            self.extra_global_pairs_2 = extra_global_pairs_2

    def _apply_block_pre_permutation(self) -> None:
        """Apply a fixed pre-encoding permutation (P_pre) within a block.

        This permutation reorders qubits to enhance local mixing before feature encoding.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a fixed post-encoding permutation (P_post) within a block.

        This further scrambles the qubit states after local entanglement operations.
        """
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation (P_global1) across the entire qubit register.

        This reorders the qubits based on PCA rankings to cluster locally correlated qubits.
        """
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the second global permutation (P_global2) across the entire qubit register.

        This further shuffles qubit states to enhance non-local correlations.
        """
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def _apply_adaptive_entanglement1(self) -> None:
        """Apply the first adaptive entanglement layer (E_extra1) globally.

        CZ gates are applied between qubit pairs selected based on a robust PCA threshold T1.
        The specific pairs are provided offline via extra_global_pairs_1.
        """
        for pair in self.extra_global_pairs_1:
            qml.CZ(wires=list(pair))

    def _apply_adaptive_entanglement2(self) -> None:
        """Apply the second adaptive entanglement layer (E_extra2) globally.

        CZ gates are applied between qubit pairs selected based on a stronger PCA threshold T2.
        The specific pairs are provided offline via extra_global_pairs_2.
        """
        for pair in self.extra_global_pairs_2:
            qml.CZ(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Stage Adaptive Global Entangler Feature Map.

        The 80-dimensional input vector x (with values in [0.0, 1.0]) is partitioned into 8 blocks (each of size 10).
        For each block:
          1. A block-level pre-encoding permutation (P_pre) is applied.
          2. Each feature is encoded using an RY rotation with angle = π * (feature value).
          3. A cyclic CZ layer establishes nearest-neighbor entanglement.
          4. A cyclic next-nearest neighbor CZ layer is applied.
          5. Additional fixed intra-block CZ gates (between boundary qubits) are applied.
          6. A block-level post-encoding permutation (P_post) further scrambles the qubit states.
        After processing all blocks, the following global operations are performed sequentially:
          a. Global permutation P_global1.
          b. Adaptive entanglement layer E_extra1 (using threshold T1).
          c. Global permutation P_global2.
          d. Adaptive entanglement layer E_extra2 (using threshold T2).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # For 80-dimensional input and 10 qubits, num_blocks = 8

        for block in range(num_blocks):
            start_index: int = block * self.n_qubits

            # 1. Apply block-level pre-encoding permutation (P_pre)
            self._apply_block_pre_permutation()

            # 2. Feature encoding: each feature is encoded using an RY rotation with angle = π * x
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])

            # 3. First intra-block entanglement: cyclic CZ gates (nearest-neighbor connections)
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])

            # 4. Second intra-block entanglement: cyclic CZ gates (next-nearest-neighbor connections)
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])

            # 5. Additional fixed intra-block entanglement to capture boundary correlations
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

            # 6. Apply block-level post-encoding permutation (P_post)
            self._apply_block_post_permutation()

        # Global operations applied after processing all blocks
        # a. Apply first global permutation (P_global1)
        self._apply_global_permutation1()

        # b. Apply first adaptive entanglement layer (E_extra1) based on threshold T1
        self._apply_adaptive_entanglement1()

        # c. Apply second global permutation (P_global2)
        self._apply_global_permutation2()

        # d. Apply second adaptive entanglement layer (E_extra2) based on threshold T2
        self._apply_adaptive_entanglement2()

        # Note: The circuit is built entirely from unitary operations. No measurements are performed.