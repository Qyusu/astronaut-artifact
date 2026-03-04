import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedAdaptiveGlobalMixerWithLightweightExtraEntanglement(BaseFeatureMap):
    """Optimized Adaptive Global Mixer with Lightweight Extra Entanglement feature map.

    This feature map partitions the 80-dimensional PCA-reduced input into 8 blocks (each of size 10) and encodes
    each block using RY rotations with angles = π * (feature value). Within each block, a cyclic CZ layer couples
    nearest-neighbor qubits, followed by a cyclic CZ layer coupling next-nearest neighbors. Additional fixed CZ gates
    connect boundary and near-boundary qubits to capture extended local correlations.

    At the global level, a first permutation (P_global1) reorders qubits informed by PCA insights. Subsequently,
    a lightweight global entanglement layer (E_light) applies CZ gates according to a fixed nearest-neighbor pattern,
    followed by an extra global entanglement layer (E_extra^(T'_robust)) that selectively couples qubit pairs based
    on a robust threshold derived from quantile analysis, median absolute deviation, and hardware-calibrated scaling.
    The circuit concludes with a final global permutation (P_global2) to maximize non-local mixing.

    Note: Although the design is hardware-adaptive and uses global mixing, it does not depend on the number of qubits.
    In our implementation, the circuit is executed on a 10-qubit simulator.
    """

    def __init__(self,
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm2: list = None,
                 e_light_pairs: list = None,
                 extra_entanglement_pairs: list = None,
                 T_robust: float = 0.5) -> None:
        """Initialize the Optimized Adaptive Global Mixer with Lightweight Extra Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the current simulator).
            global_perm1 (list, optional): List of qubit pairs defining the first global permutation (P_global1).
                Defaults to [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)].
            global_perm2 (list, optional): List of qubit pairs defining the final global permutation (P_global2).
                Defaults to pairing qubits in symmetric order.
            e_light_pairs (list, optional): List of qubit pairs for the lightweight global entanglement layer (E_light).
                Defaults to nearest-neighbor chain: [(0,1), (1,2), ..., (8,9)].
            extra_entanglement_pairs (list, optional): List of qubit pairs for the extra global entanglement layer (E_extra^(T'_robust)).
                Defaults to [(0, 4), (1, 5), (2, 6), (3, 7)].
            T_robust (float, optional): Robust threshold for selecting extra entanglement pairs. This parameter is
                indicative and used to guide hardware-calibrated scaling. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.T_robust: float = T_robust

        # Default global permutation P_global1
        if global_perm1 is None:
            self.global_perm1 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.global_perm1 = global_perm1

        # Default global permutation P_global2 as symmetric swaps
        if global_perm2 is None:
            self.global_perm2 = []
            for i in range(self.n_qubits // 2):
                self.global_perm2.append((i, self.n_qubits - 1 - i))
        else:
            self.global_perm2 = global_perm2

        # Default lightweight global entanglement (E_light): fixed nearest-neighbor connectivity in the global order
        if e_light_pairs is None:
            self.e_light_pairs = [(i, i + 1) for i in range(self.n_qubits - 1)]
        else:
            self.e_light_pairs = e_light_pairs

        # Default extra entanglement (E_extra^(T'_robust)): selective coupling based on a robustness threshold
        if extra_entanglement_pairs is None:
            self.extra_entanglement_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
        else:
            self.extra_entanglement_pairs = extra_entanglement_pairs

    def _apply_block_pre_permutation(self) -> None:
        """Apply a block-level pre-encoding permutation (P_pre) to scramble qubit ordering before encoding.

        This example uses symmetric SWAP operations between qubits at positions i and n_qubits - 1 - i.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a block-level post-encoding permutation (P_post) to further mix the qubit states.

        This example swaps adjacent qubits in pairs.
        """
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation (P_global1) across the full qubit register.
        """
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_light_entanglement(self) -> None:
        """Apply the lightweight global entanglement layer (E_light) using fixed nearest-neighbor connectivity.
        """
        for pair in self.e_light_pairs:
            qml.CZ(wires=list(pair))

    def _apply_extra_entanglement(self) -> None:
        """Apply the extra global entanglement layer (E_extra^(T'_robust)) by coupling selective qubit pairs.

        The selection of pairs is assumed to be based on a robust threshold (T_robust) derived from PCA correlations.
        """
        for pair in self.extra_entanglement_pairs:
            qml.CZ(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the final global permutation (P_global2) across the qubit register.
        """
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Adaptive Global Mixer with Lightweight Extra Entanglement feature map.

        The 80-dimensional input vector (values in [0.0, 1.0]) is divided into 8 blocks of 10 features each. For each block:
          1. A pre-encoding permutation (P_pre) scrambles the qubit order.
          2. Each of the 10 features is encoded with an RY rotation (angle = π * feature value).
          3. A cyclic CZ layer couples nearest-neighbor qubits.
          4. A cyclic CZ layer couples next-nearest neighbor qubits.
          5. Extra CZ gates connect boundary and near-boundary qubits (CZ between qubit 10 & 1 and between 9 & 2) to capture cross-block effects.
          6. A post-encoding permutation (P_post) is applied.
        After processing all blocks, global operations are executed in the following order:
          a. Global permutation P_global1.
          b. Lightweight global entanglement layer E_light.
          c. Extra global entanglement layer E_extra^(T'_robust).
          d. Final global permutation P_global2.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # Expected to be 8 for an 80-dimensional input

        for block in range(num_blocks):
            start_index: int = block * self.n_qubits
            
            # Apply block-level pre-encoding permutation (P_pre)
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
            
            # Extended cross-block entanglement within the block: couple boundary and near-boundary qubits
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])
            
            # Apply block-level post-encoding permutation (P_post)
            self._apply_block_post_permutation()
            
        # Global operations
        self._apply_global_permutation1()
        self._apply_light_entanglement()
        self._apply_extra_entanglement()
        self._apply_global_permutation2()
