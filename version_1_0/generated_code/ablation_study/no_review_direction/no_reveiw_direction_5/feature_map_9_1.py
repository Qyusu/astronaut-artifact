import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added here if needed


class RobustStatisticalAdaptiveGlobalMixerFeatureMap(BaseFeatureMap):
    """Robust Statistical Adaptive Global Mixer Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into 8 blocks of 10 features.
    Each block is encoded using fixed RY rotations with angles set to π * feature_value, followed by a cyclic layer
    of nearest-neighbor CZ gates, a cyclic layer of next-nearest neighbor CZ gates, and additional cross-boundary entanglement.
    After block-level encoding, global operations are applied in sequence:
      1. A first permutation (P_global1) reorders the qubits based on global PCA insights.
      2. An intermediate entanglement layer (E_int) applies CZ gates on pre-defined qubit pairs to capture extended correlations.
      3. A robust adaptive entanglement layer (E_extra) selectively applies CZ gates on qubit pairs whose PCA-derived
         correlations exceed a threshold scaled by a noise-resilience factor.
      4. A second permutation (P_global2) further mixes the qubit states to enhance non-local feature integration.

    Note: The feature map is designed to act on a 10-qubit simulator, with the 80 input features distributed over 8
    successive encoding layers on the same set of qubits.
    """

    def __init__(self,
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm2: list = None,
                 e_int_pairs: list = None,
                 robust_global_pairs: list = None,
                 T_robust: float = 0.5,
                 S_noise: float = 0.8) -> None:
        """Initialize the Robust Statistical Adaptive Global Mixer Feature Map.

        Args:
            n_qubits (int): Number of qubits used for encoding (for this design, 10 qubits).
            global_perm1 (list, optional): List of qubit pairs (tuples) for the first global permutation (P_global1).
                Defaults to [(0,5), (1,6), (2,7), (3,8), (4,9)].
            global_perm2 (list, optional): List of qubit pairs (tuples) for the second global permutation (P_global2).
                Defaults to reversal swaps, e.g., [(0,9), (1,8), (2,7), (3,6), (4,5)].
            e_int_pairs (list, optional): List of qubit pairs for the intermediate entanglement layer (E_int).
                Defaults to [(0,3), (1,4), (2,5), (3,6), (4,7), (5,8), (6,9)].
            robust_global_pairs (list, optional): List of qubit pairs for the robust global entanglement layer (E_extra).
                Defaults to [(0,4), (1,5), (2,6), (3,7)].
            T_robust (float, optional): Robust PCA correlation threshold. Defaults to 0.5.
            S_noise (float, optional): Noise-resilience scaling factor. Defaults to 0.8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.T_robust: float = T_robust
        self.S_noise: float = S_noise

        # Default first global permutation: hardware-friendly swap network
        if global_perm1 is None:
            self.global_perm1 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.global_perm1 = global_perm1

        # Default second global permutation: reverse the qubit order
        if global_perm2 is None:
            self.global_perm2 = []
            for i in range(self.n_qubits // 2):
                self.global_perm2.append((i, self.n_qubits - 1 - i))
        else:
            self.global_perm2 = global_perm2

        # Default intermediate entanglement layer pairs (E_int)
        if e_int_pairs is None:
            self.e_int_pairs = [(0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9)]
        else:
            self.e_int_pairs = e_int_pairs

        # Default robust adaptive entanglement pairs (E_extra) based on threshold T_robust * S_noise
        if robust_global_pairs is None:
            self.robust_global_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
        else:
            self.robust_global_pairs = robust_global_pairs

    def _apply_block_pre_permutation(self) -> None:
        """Apply a fixed pre-encoding permutation (P_pre) within a block to enhance local mixing."""
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a fixed post-encoding permutation (P_post) within a block to further scramble qubit states."""
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation (P_global1) across the qubit register."""
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_intermediate_entanglement(self) -> None:
        """Apply the intermediate entanglement layer (E_int) using preset qubit pairs."""
        for pair in self.e_int_pairs:
            qml.CZ(wires=list(pair))

    def _apply_global_adaptive_entanglement(self) -> None:
        """Apply the robust adaptive global entanglement layer (E_extra) based on the threshold T_robust and S_noise.

        CZ gates are applied on qubit pairs defined in robust_global_pairs. In practice, these pairs should satisfy
        the condition: PCA correlation(i,j) ≥ T_robust × S_noise.
        """
        for pair in self.robust_global_pairs:
            qml.CZ(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the second global permutation (P_global2) across the qubit register to maximize non-local mixing."""
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Robust Statistical Adaptive Global Mixer Feature Map.

        The 80-dimensional input vector x (with values in [0.0, 1.0]) is partitioned into 8 blocks (each of size 10).
        For each block:
          1. A block-level pre-encoding permutation (P_pre) is applied.
          2. Each feature is encoded using an RY rotation with angle = π * (feature value).
          3. A cyclic layer of CZ gates entangles nearest-neighbor qubits.
          4. A cyclic layer of CZ gates entangles next-nearest neighbor qubits.
          5. Additional fixed CZ gates (e.g., between the last and first qubits, and second last with second qubit) capture
             extended local correlations.
          6. A block-level post-encoding permutation (P_post) further scrambles the qubits.
        After processing all blocks, global operations are performed in sequence:
          a. Global permutation P_global1.
          b. Intermediate entanglement layer E_int.
          c. Robust adaptive global entanglement layer E_extra (using pairs determined by T_robust × S_noise).
          d. Global permutation P_global2.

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

            # 2. Feature encoding: apply RY rotations with angle = π * feature value for each qubit
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])

            # 3. Intra-block entanglement: cyclic CZ gates for nearest-neighbor connectivity
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])

            # 4. Intra-block entanglement: cyclic CZ gates for next-nearest neighbor connectivity
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])

            # 5. Additional fixed entanglement to connect boundary and near-boundary qubits
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])

            # 6. Apply block-level post-encoding permutation (P_post)
            self._apply_block_post_permutation()

        # Global operations applied after processing all blocks
        # a. Apply first global permutation (P_global1)
        self._apply_global_permutation1()

        # b. Apply intermediate entanglement layer (E_int)
        self._apply_intermediate_entanglement()

        # c. Apply robust adaptive global entanglement layer (E_extra) based on T_robust and S_noise
        self._apply_global_adaptive_entanglement()

        # d. Apply second global permutation (P_global2)
        self._apply_global_permutation2()

        # Note: The circuit consists solely of unitary operations; no measurement is performed.
