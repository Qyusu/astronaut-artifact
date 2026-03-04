import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SandwichedGlobalMixerFeatureMap(BaseFeatureMap):
    """Sandwiched Global Mixer Feature Map.

    This feature map encodes an 80-dimensional input (obtained via PCA) by dividing it into 8 blocks of 10 features each.
    Within each block, features are embedded with RY rotations (angle = π * x) and then entangled via two cyclic CZ layers:
      - a nearest-neighbor cyclic CZ layer,
      - a next-nearest-neighbor cyclic CZ layer,
    as well as two additional fixed CZ gates linking the boundary qubits.
    Global processing is achieved by first applying a global permutation operator (P_global1), followed by an extra global
    entanglement layer (E_extra) that couples qubit pairs with high PCA-derived correlations (based on a threshold parameter α),
    and finally a second global permutation operator (P_global2). All operations are fixed, unitary, and intended for hardware-efficient
    QSVM classification on NISQ devices.
    """

    def __init__(self, 
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm2: list = None,
                 extra_global_pairs: list = None,
                 alpha: float = 0.5) -> None:
        """Initialize the Sandwiched Global Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits (for the simulator, typically 10).
            global_perm1 (list, optional): List of qubit pairs (tuples) for the first global permutation operator (P_global1).
                Defaults to a preset swap pattern interlacing qubits.
            global_perm2 (list, optional): List of qubit pairs (tuples) for the second global permutation operator (P_global2).
                Defaults to a preset reversal swap pattern.
            extra_global_pairs (list, optional): List of qubit pairs (tuples) used in the extra global entanglement layer (E_extra),
                selected based on PCA-derived correlations exceeding threshold α. Defaults to a preset list.
            alpha (float, optional): Threshold parameter for selecting extra global entanglement pairs. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

        # Set default global permutation P_global1: interlace qubits (example for 10 qubits)
        if global_perm1 is None:
            self.global_perm1 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.global_perm1 = global_perm1

        # Set default global permutation P_global2: reverse qubit order
        if global_perm2 is None:
            self.global_perm2 = []
            for i in range(self.n_qubits // 2):
                self.global_perm2.append((i, self.n_qubits - 1 - i))
        else:
            self.global_perm2 = global_perm2

        # Set default extra global entanglement pairs (E_extra) based on high PCA correlations
        if extra_global_pairs is None:
            self.extra_global_pairs = [(0, 3), (1, 4), (2, 5), (6, 9), (7, 8)]
        else:
            self.extra_global_pairs = extra_global_pairs

    def _apply_block_pre_permutation(self) -> None:
        """Apply a fixed pre-encoding permutation (P_pre) at the block level.

        This permutation reorders qubits within the block to enable enhanced mixing. Here, a simple symmetric SWAP network is used.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a fixed post-encoding permutation (P_post) at the block level.

        This permutation further shuffles the qubit states by swapping adjacent qubits.
        """
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation operator (P_global1) on the full qubit register.

        This operation intermixes qubit states across blocks based on a preset swap pattern.
        """
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the second global permutation operator (P_global2) on the full qubit register.

        This operation further shuffles the qubits using a hardware-friendly SWAP network (e.g., reversal of qubit order).
        """
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def _apply_extra_global_entanglement(self) -> None:
        """Apply the extra global entanglement layer (E_extra) across the full qubit register.

        This layer applies CZ gates on qubit pairs that exhibit high PCA-derived correlations (exceeding threshold α).
        """
        for pair in self.extra_global_pairs:
            qml.CZ(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Sandwiched Global Mixer Feature Map.

        The 80-dimensional input vector x (features normalized to [0.0, 1.0]) is divided into 8 blocks of 10 features each.
        Within each block, the following operations are performed sequentially:
          1. Block-level pre-encoding permutation (P_pre) to reorder qubits.
          2. Feature encoding: Each feature is embedded as an RY rotation with angle = π * feature_value.
          3. First intra-block entanglement: cyclic CZ gates connecting nearest-neighbor qubits.
          4. Second intra-block entanglement: cyclic CZ gates connecting next-nearest-neighbor qubits.
          5. Additional fixed intra-block entanglement: CZ gates coupling the boundary qubits (last-first and second-last-second).
          6. Block-level post-encoding permutation (P_post) to further mix the qubits.
        After processing all blocks, three global operations are applied in sequence to enhance inter-block correlations:
          a. First global permutation operator (P_global1).
          b. Extra global entanglement layer (E_extra) applying CZ gates on selected qubit pairs.
          c. Second global permutation operator (P_global2).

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

            # 2. Feature encoding: Each feature is embedded via an RY rotation with angle = π * x[i]
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])

            # 3. First intra-block entanglement: Apply cyclic nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])

            # 4. Second intra-block entanglement: Apply cyclic next-nearest-neighbor CZ gates
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])

            # 5. Additional fixed intra-block entanglement: Coupling boundary qubits
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

            # 6. Apply block-level post-encoding permutation (P_post)
            self._apply_block_post_permutation()

        # Global operations across the full qubit register
        # a. Apply first global permutation operator (P_global1)
        self._apply_global_permutation1()

        # b. Apply extra global entanglement layer (E_extra) based on high PCA-derived correlations
        self._apply_extra_global_entanglement()

        # c. Apply second global permutation operator (P_global2)
        self._apply_global_permutation2()

        # Note: This circuit consists solely of unitary operations for quantum feature mapping; no measurements are performed.