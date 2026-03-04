import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Permutation-Interleaved Walsh-Hadamard Representative RY Feature Map

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 groups with 10 features each.
    Each feature is encoded on a qubit via an RY rotation (angle = π · x).
    Within each group, a cyclic (ring) pattern of CZ gates is applied to entangle nearby qubits.
    For disjoint encoding (n_qubits ≥ 80):
      - After local encoding, a fixed global permutation layer (P_global) reorders qubits in an interleaved fashion.
      - A Walsh-Hadamard transform is then applied to the representative qubits (the first qubit of each group, now reallocated to positions 0–7).
      - Finally, inter-group entanglement is enforced via a chain-linked CZ connectivity (connecting the last qubit of one group to the first qubit of the next) 
        and a star topology (connecting the representative qubit of group 0 with those of the other groups).
    For sequential encoding (n_qubits == 10):
      - The same 10 qubits are reused for each group in sequence. In this case the permutation layer and full inter-group connectivity
        cannot be implemented; a minimal chain connectivity combined with a representative mixing (H on the first qubit) is applied instead.

    Note: The expected input x is an 80-dimensional vector (8 groups × 10 features).
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Permutation-Interleaved Walsh-Hadamard Representative RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of feature groups. Defaults to 8.
            features_per_block (int, optional): Number of features (and qubits per group). Defaults to 10.
            rotation_scale (float, optional): Scaling factor for the RY rotations. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.rotation_scale: float = rotation_scale

    def intra_group_encoding(self, start_index: int, wires: list) -> None:
        """
        Encode a group of features using RY rotations and create cyclic entanglement with CZ gates.

        Args:
            start_index (int): The starting index in the input feature vector for this group.
            wires (list): List of qubit wires assigned to this group.
        """
        # Encode each feature in the group using an RY rotation
        for i in range(self.features_per_block):
            angle: float = self.rotation_scale * self.current_x[start_index + i]
            qml.RY(phi=angle, wires=[wires[i]])

        # Apply cyclic (ring) entanglement using CZ gates
        for i in range(self.features_per_block):
            qml.CZ(wires=[wires[i], wires[(i + 1) % self.features_per_block]])

    def apply_global_permutation(self, wires: list) -> None:
        """
        Apply a fixed global permutation layer (P_global) to reorder qubits in an interleaved fashion.

        The new ordering is defined by interleaving qubits from each group. For example, if the original ordering is 
        [0, 1, 2, ..., 79] (with groups laid out consecutively), the new ordering becomes:
           [0, 10, 20, ..., 70, 1, 11, 21, ..., 71, ..., 9, 19, 29, ..., 79]
        This brings the representative (first) qubits of each group to positions 0–7.

        Args:
            wires (list): List of qubit wire indices to be permuted.
        """
        total_qubits: int = len(wires)
        # Construct the desired new ordering: interleave qubits from each group
        new_order = []
        for j in range(self.features_per_block):
            for g in range(self.blocks):
                new_order.append(g * self.features_per_block + j)

        # Current ordering of qubits (initially same as wires)
        current_order = wires.copy()
        
        # Reorder qubits using a series of SWAP gates
        for i in range(total_qubits):
            if current_order[i] != new_order[i]:
                j = current_order.index(new_order[i])
                qml.SWAP(wires=[current_order[i], current_order[j]])
                # Update the current ordering after the swap
                current_order[i], current_order[j] = current_order[j], current_order[i]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Permutation-Interleaved Walsh-Hadamard Representative RY Feature Map.

        The circuit executes the following steps:
          1. Local encoding: Partition the 80 features into 8 groups of 10. Within each group, encode each feature via an
             RY rotation and apply cyclic CZ entanglement.
          2. Global permutation (disjoint encoding only): Reorder the qubits in an interleaved (permuted) fashion using SWAP gates.
          3. Representative mixing: Apply a Walsh-Hadamard (H) transform to the representative qubits (the first qubit of each group).
          4. Inter-group entanglement (disjoint encoding only):
             - Chain connectivity: For groups 0 to 6, apply a CZ gate between the last qubit of group g and the representative qubit of group g+1.
             - Star connectivity: For groups 1 to 7, apply a CZ gate between the representative qubit of group 0 and that of group g.

        For sequential encoding (n_qubits == features_per_block), the 10 qubits are reused sequentially for each group.
        In this case, the permutation and full inter-group connectivity layers are omitted in favor of a minimal chain link and representative mixing.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block  # 80 features expected
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must have dimension {expected_dim}.")

        # Store the input for usage in encoding routines
        self.current_x = x

        # Disjoint encoding branch: each group uses its own set of qubits (requires n_qubits >= 80)
        if self.n_qubits >= expected_dim:
            # Step 1: Local encoding for each group
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                group_wires = list(range(g * self.features_per_block, (g + 1) * self.features_per_block))
                self.intra_group_encoding(start_index, group_wires)

            # Step 2: Apply the global permutation layer to interleave qubits
            all_wires = list(range(expected_dim))
            self.apply_global_permutation(all_wires)

            # Step 3: Representative mixing: apply Hadamard on the representative qubits (now at positions 0 to blocks-1)
            for rep in range(self.blocks):
                qml.Hadamard(wires=[rep])

            # Step 4: Inter-group entanglement
            # Chain connectivity: for groups 0 to blocks-2, connect the last qubit of group g (in new ordering, at position 9*blocks + g)
            # to the representative qubit (first qubit) of group g+1 (at position g+1).
            for g in range(self.blocks - 1):
                chain_source: int = 9 * self.blocks + g  # Position of the last qubit of group g in permuted order
                chain_target: int = g + 1               # Representative qubit of group g+1
                qml.CZ(wires=[chain_source, chain_target])

            # Star connectivity: connect the representative qubit of group 0 with those of groups 1 to blocks-1
            for g in range(1, self.blocks):
                qml.CZ(wires=[0, g])

        # Sequential encoding branch: reuse the same register (n_qubits == features_per_block, e.g., 10 qubits)
        elif self.n_qubits == self.features_per_block:
            wires = list(range(self.features_per_block))
            
            # Encode the first group
            self.intra_group_encoding(start_index=0, wires=wires)
            # Representative mixing: apply Hadamard on the representative qubit (wire 0)
            qml.Hadamard(wires=[wires[0]])
            
            # For subsequent groups, apply a minimal chain connectivity and then encode the group
            for g in range(1, self.blocks):
                # Minimal chain connectivity: connect the last qubit and the first qubit
                qml.CZ(wires=[wires[-1], wires[0]])
                
                # Encode the next group
                start_index: int = g * self.features_per_block
                self.intra_group_encoding(start_index, wires)
                
                # Apply representative mixing
                qml.Hadamard(wires=[wires[0]])
        else:
            raise ValueError(f"Unsupported qubit configuration: use n_qubits == {self.features_per_block} for sequential encoding or n_qubits >= {expected_dim} for disjoint encoding.")

        return
