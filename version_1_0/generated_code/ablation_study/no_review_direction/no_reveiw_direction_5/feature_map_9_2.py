import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HardwareTailoredIntermediateGlobalEntanglerFeatureMap(BaseFeatureMap):
    """Hardware-Tailored Intermediate Global Entangler Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced feature vector by dividing it into 8 blocks, each of size 10.
    For each block, 10 features are encoded via RY rotations (with angles = π * x), followed by dual intra-block entanglement layers:
      - A cyclic CZ layer coupling nearest-neighbor qubits,
      - A cyclic CZ layer coupling next-nearest neighbor qubits,
    together with additional fixed CZ gates that connect the block boundaries.
    After block-level encoding, global operations are applied sequentially:
      1. A first permutation (P_global1) reorders the qubits based on PCA insights.
      2. An intermediate entanglement layer (E_int2) applies CZ gates on a fixed, hardware-tailored pattern, 
         here defined as a nearest-neighbor chain in the globally permuted order.
      3. A second permutation (P_global2) further mixes the qubits.
      4. An extra entanglement layer (E_extra) couples additional high PCA-correlated qubit pairs.
    
    Note: Although the design is hardware-tailored, it does not depend on the number of qubits. In our case, the circuit
    is executed on a 10-qubit simulator. 
    """
    
    def __init__(self,
                 n_qubits: int,
                 global_perm1: list = None,
                 global_perm2: list = None,
                 e_int2_pairs: list = None,
                 extra_entanglement_pairs: list = None) -> None:
        """Initialize the Hardware-Tailored Intermediate Global Entangler Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the current simulator).
            global_perm1 (list, optional): List of qubit pairs for the first global permutation (P_global1).
                Defaults to [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)].
            global_perm2 (list, optional): List of qubit pairs for the second global permutation (P_global2).
                Defaults to [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)].
            e_int2_pairs (list, optional): List of qubit pairs for the intermediate entanglement layer (E_int2).
                Defaults to [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)] corresponding to a fixed nearest-neighbor chain.
            extra_entanglement_pairs (list, optional): List of additional qubit pairs for the extra entanglement layer (E_extra).
                Defaults to [(0, 4), (1, 5), (2, 6), (3, 7)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        if global_perm1 is None:
            self.global_perm1 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.global_perm1 = global_perm1

        if global_perm2 is None:
            self.global_perm2 = []
            for i in range(self.n_qubits // 2):
                self.global_perm2.append((i, self.n_qubits - 1 - i))
        else:
            self.global_perm2 = global_perm2

        if e_int2_pairs is None:
            self.e_int2_pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        else:
            self.e_int2_pairs = e_int2_pairs

        if extra_entanglement_pairs is None:
            self.extra_entanglement_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
        else:
            self.extra_entanglement_pairs = extra_entanglement_pairs

    def _apply_block_pre_permutation(self) -> None:
        """Apply a block-level pre-encoding permutation (P_pre) to scramble qubit ordering before encoding."""
        # Swap qubits in symmetric pairs: (0, n_qubits-1), (1, n_qubits-2), ...
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

    def _apply_block_post_permutation(self) -> None:
        """Apply a block-level post-encoding permutation (P_post) to further mix the qubit states."""
        # Swap adjacent qubits in pairs
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_permutation1(self) -> None:
        """Apply the first global permutation (P_global1) across the whole qubit register."""
        for pair in self.global_perm1:
            qml.SWAP(wires=list(pair))

    def _apply_intermediate_entanglement2(self) -> None:
        """Apply the intermediate entanglement layer (E_int2) as a fixed hardware-tailored CZ chain.

        This layer couples qubits according to the fixed pattern provided by e_int2_pairs,
        representing a nearest-neighbor chain in the globally permuted order.
        """
        for pair in self.e_int2_pairs:
            qml.CZ(wires=list(pair))

    def _apply_global_permutation2(self) -> None:
        """Apply the second global permutation (P_global2) across the qubit register."""
        for pair in self.global_perm2:
            qml.SWAP(wires=list(pair))

    def _apply_extra_entanglement(self) -> None:
        """Apply the extra entanglement layer (E_extra) coupling additional high PCA-correlated qubit pairs."""
        for pair in self.extra_entanglement_pairs:
            qml.CZ(wires=list(pair))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hardware-Tailored Intermediate Global Entangler Feature Map.

        The 80-dimensional input vector (with values in [0.0, 1.0]) is divided into 8 blocks, each of size 10.
        In each block:
          1. A block-level pre-encoding permutation (P_pre) is applied.
          2. Each of the 10 features is encoded via an RY rotation with angle = π * (feature value).
          3. A cyclic CZ layer entangles nearest-neighbor qubits.
          4. A cyclic CZ layer entangles next-nearest neighbor qubits.
          5. Additional fixed CZ gates couple the boundary and near-boundary qubits (connecting the last with the first, and second last with the second).
          6. A block-level post-encoding permutation (P_post) is applied.
        After processing all 8 blocks, global operations are executed in the following order:
          a. Global permutation P_global1.
          b. Intermediate entanglement layer E_int2.
          c. Global permutation P_global2.
          d. Extra entanglement layer E_extra.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        num_features: int = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature length ({num_features}) must be a multiple of n_qubits ({self.n_qubits}).")

        num_blocks: int = num_features // self.n_qubits  # Should be 8 for an 80-dimensional input

        for block in range(num_blocks):
            start_index: int = block * self.n_qubits
            
            # Apply block-level pre-encoding permutation (P_pre)
            self._apply_block_pre_permutation()
            
            # Encode each feature in the block using an RY rotation with angle = π * feature_value
            for i in range(self.n_qubits):
                angle: float = np.pi * x[start_index + i]
                qml.RY(phi=angle, wires=[i])
            
            # Intra-block entanglement: cyclic CZ for nearest-neighbor coupling
            for i in range(self.n_qubits):
                next_idx: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_idx])
            
            # Intra-block entanglement: cyclic CZ for next-nearest neighbor coupling
            for i in range(self.n_qubits):
                next2_idx: int = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, next2_idx])
            
            # Additional fixed entanglement: connect boundary and near-boundary qubits
            qml.CZ(wires=[self.n_qubits - 1, 0])
            qml.CZ(wires=[self.n_qubits - 2, 1])
            
            # Apply block-level post-encoding permutation (P_post)
            self._apply_block_post_permutation()
            
        # Global operations applied after processing all blocks
        self._apply_global_permutation1()
        self._apply_intermediate_entanglement2()
        self._apply_global_permutation2()
        self._apply_extra_entanglement()
