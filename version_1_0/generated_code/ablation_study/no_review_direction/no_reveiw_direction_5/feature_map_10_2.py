import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SplitPermutationWithFinalRobustEntanglerFeatureMap(BaseFeatureMap):
    """Split Permutation with Final Robust Entangler Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced feature vector into 8 blocks (each of 10 features) and
    encodes each block on a 10-qubit register via RY rotations (angle = π * feature value). Within each block, a
    cyclic CZ layer couples nearest-neighbor qubits followed by a next-nearest neighbor CZ layer, as well as extra
    CZ connections linking boundary and near-boundary qubits.

    At the global level, three permutation operators (P_global1, P_global_mid, P_global2) are applied, interleaved with
    a fixed entanglement layer (E_fixed1) based on a nearest-neighbor chain, and an adaptive extra entanglement layer
    (E_extra^(T''_robust)) that selectively couples qubit pairs based on a robust threshold derived from PCA correlations.

    The overall unitary is given by:
      U(x) = P_global2 · E_extra^(T''_robust) · P_global_mid · E_fixed1 · P_global1 · (⊗_{l=0}^{7}[P_post^(l) · U_block^(l) · P_pre^(l)])
    where U_block^(l) encodes the l-th block of features.
    """

    def __init__(self,
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm_mid: list = None,
                 global_perm2: list = None,
                 fixed_entanglement_pairs: list = None,
                 extra_entanglement_pairs: list = None,
                 T_robust: float = 0.5) -> None:
        """Initialize the Split Permutation with Final Robust Entangler Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for this feature map).
            global_perm1 (list, optional): Pairs for the first global permutation (P_global1). Defaults to [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)].
            global_perm_mid (list, optional): Pairs for the mid-level permutation (P_global_mid). Defaults to [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)].
            global_perm2 (list, optional): Pairs for the final global permutation (P_global2). Defaults to symmetric swaps.
            fixed_entanglement_pairs (list, optional): Pairs for the fixed entanglement layer (E_fixed1), typically a
                nearest-neighbor chain. Defaults to [(0, 1), (1, 2), ..., (8, 9)].
            extra_entanglement_pairs (list, optional): Pairs for the adaptive extra entanglement layer (E_extra^(T''_robust)).
                Defaults to [(0, 4), (1, 5), (2, 6), (3, 7)].
            T_robust (float, optional): Robust threshold for selecting extra entanglement pairs. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.T_robust = T_robust

        # Global permutation P_global1
        if global_perm1 is None:
            self.global_perm1 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.global_perm1 = global_perm1

        # Mid-level global permutation P_global_mid
        if global_perm_mid is None:
            self.global_perm_mid = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        else:
            self.global_perm_mid = global_perm_mid

        # Final global permutation P_global2
        if global_perm2 is None:
            self.global_perm2 = []
            for i in range(self.n_qubits // 2):
                self.global_perm2.append((i, self.n_qubits - 1 - i))
        else:
            self.global_perm2 = global_perm2

        # Fixed entanglement layer E_fixed1: nearest-neighbor chain
        if fixed_entanglement_pairs is None:
            self.fixed_entanglement_pairs = [(i, i + 1) for i in range(self.n_qubits - 1)]
        else:
            self.fixed_entanglement_pairs = fixed_entanglement_pairs

        # Extra adaptive entanglement layer E_extra^(T''_robust)
        if extra_entanglement_pairs is None:
            self.extra_entanglement_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
        else:
            self.extra_entanglement_pairs = extra_entanglement_pairs

    def _apply_block_pre_permutation(self) -> None:
        """Apply a block-level pre-encoding permutation (P_pre) using SWAP gates.

        Example: Swap qubits 0 and 9, 1 and 8, etc.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a block-level post-encoding permutation (P_post) using SWAP gates.

        Example: Swap adjacent qubits in pairs.
        """
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation (P_global1) across the qubit register.
        """
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_fixed_entanglement(self) -> None:
        """Apply the fixed entanglement layer (E_fixed1) using a nearest-neighbor coupling pattern.
        """
        for pair in self.fixed_entanglement_pairs:
            qml.CZ(wires=list(pair))

    def _apply_global_mid_permutation(self) -> None:
        """Apply the mid-level global permutation (P_global_mid) across the qubit register.
        """
        for pair in self.global_perm_mid:
            qml.SWAP(wires=list(pair))

    def _apply_extra_entanglement(self) -> None:
        """Apply the adaptive extra entanglement layer (E_extra^(T''_robust)) by coupling selective qubit pairs.

        The selection of qubit pairs is based on a robust threshold T_robust, with pairs provided in extra_entanglement_pairs.
        """
        for pair in self.extra_entanglement_pairs:
            qml.CZ(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the final global permutation (P_global2) across the qubit register.
        """
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Split Permutation with Final Robust Entangler Feature Map.
        
        The input x is an 80-dimensional vector (values in [0.0, 1.0]) that is partitioned into 8 blocks of 10 features each.
        For each block:
          1. A pre-encoding permutation (P_pre) is applied.
          2. Each of the 10 features is encoded using an RY rotation with angle = π * feature value.
          3. A cyclic CZ layer couples nearest-neighbor qubits.
          4. A cyclic CZ layer couples next-nearest neighbor qubits.
          5. Extended entanglement connects boundary and near-boundary qubits (CZ between qubit 9 & 0 and between 8 & 1).
          6. A post-encoding permutation (P_post) is applied.
        Global operations are then executed in the following sequence:
          a. Global permutation P_global1.
          b. Fixed entanglement layer E_fixed1.
          c. Mid-level global permutation P_global_mid.
          d. Adaptive extra entanglement layer E_extra^(T''_robust).
          e. Final global permutation P_global2.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")
        num_blocks: int = num_features // self.n_qubits  # Expected to be 8 blocks for an 80-dimensional input

        # Process each block sequentially
        for block in range(num_blocks):
            start_index: int = block * self.n_qubits

            # Apply block-level pre-encoding permutation (P_pre^(l))
            self._apply_block_pre_permutation()

            # Encode each feature in the block using an RY rotation (angle = π * feature value)
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])

            # Intra-block entanglement: cyclic CZ layer for nearest-neighbor coupling
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])

            # Intra-block entanglement: cyclic CZ layer for next-nearest neighbor coupling
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])

            # Extended entanglement within the block: connect boundary and near-boundary qubits
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

            # Apply block-level post-encoding permutation (P_post^(l))
            self._apply_block_post_permutation()

        # Global operations
        self._apply_global_permutation1()
        self._apply_fixed_entanglement()
        self._apply_global_mid_permutation()
        self._apply_extra_entanglement()
        self._apply_global_permutation2()
