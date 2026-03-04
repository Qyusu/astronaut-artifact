import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TwoStageGlobalMixerFeatureMap(BaseFeatureMap):
    """Two-Stage Global Mixer Feature Map.

    This feature map encodes an 80-dimensional input (obtained via PCA) by partitioning it
    into 8 blocks of 10 features each. Within each block, the features are embedded using
    RY rotations (with angle scaled by π) and then processed by two sequential cyclic CZ layers:
    one connecting nearest-neighbor qubits and another connecting next-nearest neighbors.
    Additional fixed CZ gates are applied at block boundaries to enforce extended cross-block
    entanglement. After processing all blocks, two global permutation stages (P_global1 and
    P_global2) are applied to the entire register, followed by an extra global entanglement
    layer (E_extra) that couples qubit pairs determined from high PCA correlations. This fixed,
    non-trainable circuit is designed for hardware-efficient implementation on a 10-qubit simulator.
    """

    def __init__(self, 
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm2: list = None,
                 extra_global_pairs: list = None) -> None:
        """Initialize the Two-Stage Global Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            global_perm1 (list, optional): List of qubit pairs (tuples) for the first global permutation P_global1.
                Defaults to a preset permutation that swaps qubits to interlace the register.
            global_perm2 (list, optional): List of qubit pairs (tuples) for the second global permutation P_global2.
                Defaults to a preset reversal permutation.
            extra_global_pairs (list, optional): List of qubit pairs (tuples) defining extra global entanglement E_extra.
                Defaults to a preset list based on high PCA correlations.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Default global permutation P_global1: swap pairs to interlace qubits
        if global_perm1 is None:
            self.global_perm1 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.global_perm1 = global_perm1

        # Default global permutation P_global2: reverse the qubit order
        if global_perm2 is None:
            self.global_perm2 = []
            for i in range(self.n_qubits // 2):
                self.global_perm2.append((i, self.n_qubits - 1 - i))
        else:
            self.global_perm2 = global_perm2

        # Default extra global entanglement pairs (E_extra) based on high PCA correlations
        if extra_global_pairs is None:
            self.extra_global_pairs = [(0, 3), (1, 4), (2, 5), (6, 9), (7, 8)]
        else:
            self.extra_global_pairs = extra_global_pairs

    def _apply_block_pre_permutation(self) -> None:
        """Apply a fixed pre-encoding permutation (P_pre) at the block level.

        This function reorders the qubits within the block. Here, as a placeholder, we reverse the order
        of qubits via pairwise SWAP operations.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a fixed post-entanglement permutation (P_post) at the block level.

        This permutation further mixes the qubit states within the block by swapping adjacent qubits.
        """
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation operator (P_global1) on the full qubit register.

        This permutation is defined by a predetermined set of SWAP operations derived from global PCA insights.
        """
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the second global permutation operator (P_global2) on the full qubit register.

        This permutation further shuffles the qubits based on a fixed reversal (or any other predetermined pattern).
        """
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def _apply_extra_global_entanglement(self) -> None:
        """Apply the extra global entanglement layer (E_extra) on the full qubit register.

        This layer applies CZ gates on qubit pairs determined from high PCA correlations that were not previously connected.
        """
        for pair in self.extra_global_pairs:
            qml.CZ(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Two-Stage Global Mixer Feature Map.

        The 80-dimensional input vector x (with values normalized to [0.0, 1.0]) is divided into 8 blocks of 10 features each.
        For each block, the following operations are executed in order:
          1. Block-level pre-encoding permutation (P_pre) to reorder qubits.
          2. Feature encoding: Each of the 10 features is embedded via an RY rotation with angle = π * feature_value.
          3. First intra-block entanglement: Cyclic CZ gates connecting nearest-neighbor qubits (with wrap-around).
          4. Second intra-block entanglement: Cyclic CZ gates connecting next-nearest-neighbor qubits (with wrap-around).
          5. Fixed extra intra-block entanglement: CZ gates between the last and first qubit, and between the second-last and second qubit.
          6. Block-level post-entanglement permutation (P_post) to further mix the qubits.
        After processing all blocks sequentially, the circuit applies the following global operations:
          7. First global permutation operator (P_global1) across the entire register.
          8. Second global permutation operator (P_global2) across the entire register.
          9. Extra global entanglement layer (E_extra) coupling qubit pairs from high PCA correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # For an 80-dimensional input with 10 features/block, num_blocks = 8

        for block in range(num_blocks):
            start_index: int = block * self.n_qubits

            # 1. Apply block-level pre-encoding permutation (P_pre)
            self._apply_block_pre_permutation()

            # 2. Feature encoding: Apply RY rotations with angle = π * feature_value
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])

            # 3. First intra-block entanglement: Cyclic nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])

            # 4. Second intra-block entanglement: Cyclic next-nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])

            # 5. Fixed extra intra-block entanglement: 
            #    CZ between the last qubit and the first, and between the second-last and second qubit
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

            # 6. Apply block-level post-entanglement permutation (P_post)
            self._apply_block_post_permutation()

        # 7. Apply first global permutation operator (P_global1)
        self._apply_global_permutation1()

        # 8. Apply second global permutation operator (P_global2)
        self._apply_global_permutation2()

        # 9. Apply the extra global entanglement layer (E_extra)
        self._apply_extra_global_entanglement()

        # Note: The circuit solely comprises unitary operations for feature mapping; no measurements are performed.