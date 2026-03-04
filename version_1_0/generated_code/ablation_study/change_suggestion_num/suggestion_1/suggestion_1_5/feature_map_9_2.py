import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Global Permutation Interleaved Chain-Star RY Feature Map

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 groups of 10 features each.
    For each group, the features are encoded by applying an RY rotation with angle = π * x for each feature, 
    followed by a cyclic (ring) entanglement using controlled-Z (CZ) gates between adjacent qubits (with wrap-around).
    After processing all groups, a fixed global permutation layer is applied to reorder the qubits -- here,
    implemented as a global reversal of the qubit register -- to break symmetric patterns and encourage novel
    interference effects. Finally, inter-group connectivity is induced via a chain-linked structure (CZ
    between the last qubit of one group and the first qubit of the next) and a star connectivity (entangling
    the first qubit of the first group with the first qubit of each subsequent group) in the disjoint case.

    In the sequential encoding scenario (when n_qubits equals the group size, e.g. 10), the same qubits
    are reused for each of the 8 groups. In this case, the circuit applies the intra-group encoding, a global
    permutation, and chain linking between consecutive groups. Star connectivity is omitted under sequential
    encoding due to qubit reuse.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Global Permutation Interleaved Chain-Star RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of feature groups. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
            rotation_scale (float, optional): Scaling factor for the RY rotations. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.rotation_scale: float = rotation_scale

    def global_permutation(self, total_wires: int) -> None:
        """
        Apply a fixed global permutation to reorder the qubits.
        Here, we implement a simple global reversal permutation using SWAP gates.

        Args:
            total_wires (int): Total number of wires (qubits) to permute.
        """
        for j in range(total_wires // 2):
            qml.SWAP(wires=[j, total_wires - 1 - j])

    def intra_group_encoding(self, start_index: int, wires: list) -> None:
        """
        Encode a single group of features and apply cyclic entanglement.

        Args:
            start_index (int): Starting index in the feature vector for this group.
            wires (list): List of qubit wires assigned to this group.
        """
        # Encode features via RY rotations
        for i in range(self.features_per_block):
            angle: float = self.rotation_scale * self.current_x[start_index + i]
            qml.RY(phi=angle, wires=[wires[i]])
        
        # Apply cyclic (ring) entanglement with CZ gates
        for i in range(self.features_per_block):
            qml.CZ(wires=[wires[i], wires[(i + 1) % self.features_per_block]])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Global Permutation Interleaved Chain-Star RY Feature Map.

        The circuit performs the following operations:
          1. Intra-group encoding: Partition the 80 features into 8 groups of 10. For each group, encode each
             feature with an RY rotation and induce cyclic entanglement via a ring of CZ gates.
          2. Global permutation: A fixed global permutation (implemented as a reversal of the qubit register)
             is applied to reorder the qubits and promote interference.
          3. Inter-group chain linking (disjoint encoding): For groups 0 to 6, apply a CZ gate between the
             last qubit of one group and the first qubit of the next.
          4. Star connectivity (disjoint encoding): Connect the first qubit of group 0 to the first qubit of
             each subsequent group.

        In the sequential encoding scenario (n_qubits == features_per_block), the same 10 qubits are reused
        for all groups. In this case, after encoding each group the circuit applies a global permutation and
        a chain-linked CZ (between qubit 9 and qubit 0) before encoding the next group. Star connectivity is
        omitted in sequential encoding.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must have dimension {expected_dim}.")

        # Store the current input vector for use in helper routines
        self.current_x = x

        # Disjoint encoding: use separate qubit registers if available
        if self.n_qubits >= expected_dim:
            # Intra-group encoding for each group using its own set of qubits
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                group_wires = list(range(g * self.features_per_block, (g + 1) * self.features_per_block))
                self.intra_group_encoding(start_index, group_wires)
            
            # Apply global permutation layer (global reversal) on all qubits
            self.global_permutation(total_wires=expected_dim)
            
            # Chain-linked inter-group connectivity: connect the last qubit of group g to the first qubit of group g+1
            for g in range(self.blocks - 1):
                group0_wires = list(range(g * self.features_per_block, (g + 1) * self.features_per_block))
                group1_wires = list(range((g + 1) * self.features_per_block, (g + 2) * self.features_per_block))
                qml.CZ(wires=[group0_wires[-1], group1_wires[0]])
            
            # Star global entanglement: connect the first qubit of group 0 with the first qubit of groups 1 to 7
            for g in range(1, self.blocks):
                group_g_wires = list(range(g * self.features_per_block, (g + 1) * self.features_per_block))
                qml.CZ(wires=[0, group_g_wires[0]])
                
        # Sequential encoding: reuse the same qubits (n_qubits == features_per_block, e.g., 10 qubits)
        elif self.n_qubits == self.features_per_block:
            wires = list(range(self.features_per_block))
            
            # Encode group 0
            self.intra_group_encoding(start_index=0, wires=wires)
            # Apply global permutation on the register
            self.global_permutation(total_wires=self.features_per_block)
            
            # Process subsequent groups sequentially
            for g in range(1, self.blocks):
                # Chain-linked connectivity: connect the last qubit to the first qubit before encoding next group
                qml.CZ(wires=[wires[-1], wires[0]])
                
                start_index: int = g * self.features_per_block
                self.intra_group_encoding(start_index, wires)
                # Apply global permutation after each group's encoding to simulate interleaving
                self.global_permutation(total_wires=self.features_per_block)
        else:
            raise ValueError(f"Unsupported qubit configuration: use n_qubits == {self.features_per_block} for sequential encoding or n_qubits >= {expected_dim} for disjoint encoding.")

        return
