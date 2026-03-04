import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Permutation-Enhanced Dual-Link Chain-Star RY Feature Map

    This feature map encodes 80 PCA-reduced features partitioned into 8 sequential groups of 10 features each.
    For each group, every feature is embedded via a fixed RY rotation with angle (rotation_scale * x).
    Then a cyclic (ring-based) CZ entanglement is applied to capture intra-group correlations.
    A fixed permutation layer (here implemented as a reversal of qubit order via SWAP gates) is applied to
    decorrelate symmetric patterns and hardware noise. In the ideal, disjoint encoding (when sufficient qubits
    are available), a dual-link inter-group connectivity is applied, consisting of a chain coupling (linking the
    last qubit of one group to the first qubit of the next) and a central coupling (linking the fifth qubits).
    Finally, a star connectivity layer entangles the first qubit of group 0 (hub) with the first qubit of all
    other groups.

    Note:
      - In a disjoint encoding scenario (n_qubits >= 80), each group is mapped to its own set of 10 qubits, and
        all inter-group couplings (both dual-link and star connectivity) are applied.
      - In a sequential encoding scenario (n_qubits == 10), the same 10 qubits are reused for all 8 groups.
        In this case, to avoid unphysical operations (such as a CZ on the same qubit), only the chain connectivity
        is implemented between groups, and the central dual-link as well as the star connectivity layers are omitted.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Permutation-Enhanced Dual-Link Chain-Star RY Feature Map.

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

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Permutation-Enhanced Dual-Link Chain-Star RY Feature Map.

        The circuit applies the following sequence of operations:
         1. Intra-group encoding: Partition the 80 features into 8 groups of 10 features. For each group:
              - Encode each feature using an RY rotation with angle = rotation_scale * x_i.
              - Apply cyclic entanglement by connecting qubits in a ring with CZ gates.
         2. Permutation layer: Apply a fixed qubit permutation (here, reverse the order inside the group via SWAP gates).
         3. Inter-group dual-link connectivity (only in disjoint encoding):
              - Chain link: Connect the last (10th) qubit of group g with the first qubit of group g+1.
              - Central link: Connect the central (5th) qubit of group g with that of group g+1.
         4. Star connectivity (only in disjoint encoding):
              - Connect the first qubit of group 0 (hub) with the first qubit of groups 1 to 7.

        For sequential encoding (n_qubits == features_per_block), the same 10 qubits are reused for all groups.
        In this case, only the chain connectivity is implemented between groups, while the dual-link central and
        star connectivity layers are omitted.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must have dimension {expected_dim}.")

        # Disjoint encoding: When enough qubits are available (n_qubits >= 80)
        if self.n_qubits >= expected_dim:
            # Process each group on its own set of qubits
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                group_wires = list(range(start_index, start_index + self.features_per_block))

                # Intra-group: Encode features with RY rotations
                for i in range(self.features_per_block):
                    angle: float = self.rotation_scale * x[start_index + i]
                    qml.RY(phi=angle, wires=[group_wires[i]])

                # Intra-group: Apply cyclic (ring) CZ entanglement
                for i in range(self.features_per_block):
                    qml.CZ(wires=[group_wires[i], group_wires[(i + 1) % self.features_per_block]])

                # Permutation layer: Reverse the qubit order within the group
                for j in range(self.features_per_block // 2):
                    qml.SWAP(wires=[group_wires[j], group_wires[self.features_per_block - 1 - j]])

            # Inter-group dual-link connectivity
            # Chain linking: connect the last qubit of group g with the first qubit of group g+1
            # After reversal, the logical ordering in a group is defined as:
            #   Logical first qubit: group_wires[0] (holds originally the last element)
            #   Logical last qubit: group_wires[-1] (holds originally the first element)
            for g in range(self.blocks - 1):
                # Chain: connect group g's last logical qubit (physical wire: g*features_per_block + (self.features_per_block - 1))
                # with group g+1's first logical qubit (physical wire: (g+1)*features_per_block)
                qml.CZ(wires=[g * self.features_per_block + (self.features_per_block - 1), (g + 1) * self.features_per_block])

                # Dual-link central connection: connect the central (5th) qubit of consecutive groups
                # For a 10-qubit group, the 5th qubit (1-indexed) is at index 4
                qml.CZ(wires=[g * self.features_per_block + 4, (g + 1) * self.features_per_block + 4])

            # Star connectivity: Connect the first qubit of group 0 (hub) with the first qubit of groups 1 to 7
            for g in range(1, self.blocks):
                qml.CZ(wires=[0, g * self.features_per_block])

        # Sequential encoding: When only 10 qubits are available (n_qubits == features_per_block)
        elif self.n_qubits == self.features_per_block:
            # Process group 0 on the available qubits
            for i in range(self.features_per_block):
                angle: float = self.rotation_scale * x[i]
                qml.RY(phi=angle, wires=[i])
            for i in range(self.features_per_block):
                qml.CZ(wires=[i, (i + 1) % self.features_per_block])
            # Permutation: Reverse qubit order within the register
            for j in range(self.features_per_block // 2):
                qml.SWAP(wires=[j, self.features_per_block - 1 - j])

            # Process subsequent groups sequentially
            for g in range(1, self.blocks):
                # Inter-group chain connectivity: connect previous group's logical last and next group's logical first
                # In sequential mode, after permutation, the previous group has logical last in qubit index (self.features_per_block - 1)
                # and the next group will be encoded starting from qubit index 0.
                qml.CZ(wires=[self.features_per_block - 1, 0])
                
                # Note: Dual-link central and star connectivity are omitted in sequential encoding
                # due to the qubit reuse constraints.

                start_index = g * self.features_per_block
                # Encode the new group
                for i in range(self.features_per_block):
                    angle: float = self.rotation_scale * x[start_index + i]
                    qml.RY(phi=angle, wires=[i])
                for i in range(self.features_per_block):
                    qml.CZ(wires=[i, (i + 1) % self.features_per_block])
                # Apply permutation (reversal) on the register
                for j in range(self.features_per_block // 2):
                    qml.SWAP(wires=[j, self.features_per_block - 1 - j])
        else:
            raise ValueError(
                f"Unsupported qubit configuration: for sequential encoding, n_qubits must equal {self.features_per_block}, "
                f"or disjoint encoding, n_qubits should be at least {self.blocks * self.features_per_block}."
            )

        return
