import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Walsh-Hadamard Mixing Dual-Link Chain-Star RY Feature Map

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 groups of 10 features each.
    For each group, every feature is encoded via an RY rotation with angle = π * x, and the qubits in the group
    are entangled in a cyclic (ring) pattern using CZ gates. After all groups are encoded, a global mixing layer
    is applied by performing a Walsh-Hadamard (H) transform on every qubit. Then, inter-group connectivity is
    established using a dual-link chain: one CZ gate connects the last qubit of one group to the first qubit of the
    next, and another CZ gate connects the central (5th) qubits of successive groups. Finally, a star
    connectivity layer entangles the first qubit of group 0 with the first qubit of each subsequent group.

    For devices with sufficient qubits (i.e. n_qubits ≥ 80), each group is mapped to its own register (disjoint encoding).
    When n_qubits equals the group size (10 qubits in this design), a sequential encoding is performed by reusing
    the same register. In sequential encoding, due to qubit reuse, the dual-link chain and star connectivity layers
    are partially or fully omitted.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Walsh-Hadamard Mixing Dual-Link Chain-Star RY Feature Map.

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
        Encode a single group of features using RY rotations and apply cyclic (ring) entanglement via CZ gates.

        Args:
            start_index (int): The starting index in the input feature vector for this group.
            wires (list): List of qubit wires assigned to this group.
        """
        # Apply RY rotations for feature encoding
        for i in range(self.features_per_block):
            angle: float = self.rotation_scale * self.current_x[start_index + i]
            qml.RY(phi=angle, wires=[wires[i]])

        # Apply cyclic entanglement using CZ gates in a ring structure
        for i in range(self.features_per_block):
            qml.CZ(wires=[wires[i], wires[(i + 1) % self.features_per_block]])

    def global_mixing(self, wires: list) -> None:
        """
        Apply a Walsh-Hadamard transform (global mixing layer) on each qubit.

        Args:
            wires (list): List of qubit wires to apply the Hadamard gate.
        """
        for wire in wires:
            qml.Hadamard(wires=[wire])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Walsh-Hadamard Mixing Dual-Link Chain-Star RY Feature Map.

        The circuit performs the following operations:
          1. Intra-group encoding: Partition the 80 features into 8 groups of 10 features each. Within each group,
             encode each feature with an RY rotation and entangle the qubits in a cyclic ring using CZ gates.
          2. Global mixing: Apply a Walsh-Hadamard transform (H gate) to every qubit, mixing the state in the
             frequency domain.
          3. Dual-link chain connectivity (disjoint encoding): For groups 0 to 6, apply two CZ gates between each
             pair of successive groups: one connecting the last qubit of a group to the first qubit of the next, and
             another connecting the central (5th) qubits of the groups.
          4. Star connectivity (disjoint encoding): Entangle the first qubit of group 0 with the first qubit of each
             subsequent group to integrate global correlations.

        For sequential encoding (n_qubits == features_per_block), the same register is reused, and due to qubit reuse,
        the dual-link chain and star connectivity layers are omitted (or simplified) to avoid overwriting information.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must have dimension {expected_dim}.")

        # Store the input for use in encoding routines
        self.current_x = x

        # Disjoint encoding: each group is encoded on its own set of qubits
        if self.n_qubits >= expected_dim:
            # Intra-group encoding for each of the 8 groups
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                group_wires = list(range(g * self.features_per_block, (g + 1) * self.features_per_block))
                self.intra_group_encoding(start_index, group_wires)

            # Global mixing: apply Hadamard on all qubits
            all_wires = list(range(expected_dim))
            self.global_mixing(all_wires)

            # Dual-link chain connectivity: for groups 0 to 6, connect the groups via two CZ gates
            for g in range(self.blocks - 1):
                group_current = list(range(g * self.features_per_block, (g + 1) * self.features_per_block))
                group_next = list(range((g + 1) * self.features_per_block, (g + 2) * self.features_per_block))

                # Chain connectivity: connect last qubit of current group to first qubit of next group
                qml.CZ(wires=[group_current[-1], group_next[0]])
                
                # Dual-link connectivity: connect central qubits (5th qubit; index 4) of adjacent groups
                qml.CZ(wires=[group_current[4], group_next[4]])

            # Star connectivity: connect the first qubit of group 0 with the first qubit of each subsequent group
            for g in range(1, self.blocks):
                group_wires = list(range(g * self.features_per_block, (g + 1) * self.features_per_block))
                qml.CZ(wires=[0, group_wires[0]])

        # Sequential encoding: reuse the same register (n_qubits == features_per_block, e.g., 10 qubits)
        elif self.n_qubits == self.features_per_block:
            wires = list(range(self.features_per_block))

            # Encode the first group
            self.intra_group_encoding(start_index=0, wires=wires)
            self.global_mixing(wires)
            
            # For subsequent groups, we apply a simplified inter-group connectivity
            # Note: Due to qubit reuse, dual-link chain and star connectivity layers are omitted to avoid state overwriting.
            for g in range(1, self.blocks):
                # Apply chain connectivity: connect the last qubit and the first qubit as a minimal inter-group link
                qml.CZ(wires=[wires[-1], wires[0]])

                # Encode the next group
                start_index: int = g * self.features_per_block
                self.intra_group_encoding(start_index, wires)
                self.global_mixing(wires)
        else:
            raise ValueError(f"Unsupported qubit configuration: use n_qubits == {self.features_per_block} for sequential encoding or n_qubits >= {expected_dim} for disjoint encoding.")

        return
