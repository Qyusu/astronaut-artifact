import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Star-Enhanced Dual-Link Chain RY Feature Map

    This feature map encodes 80 PCA-reduced features divided into 8 groups (blocks) of 10 features each.
    Each feature is encoded onto a qubit via an RY rotation with an angle of π * α * x where α is a fixed scaling
    parameter (default 1.0). Within each group, a cyclic (ring-based) series of CZ gates is applied to entangle
    the qubits in parallel where possible. For inter-group connectivity, a dual-link chain strategy is used:
      - One CZ gate connects the last qubit of the current group to the first qubit of the next group.
      - A second CZ gate links the central qubits (the 5th qubit in 1-indexed notation, i.e. index 4 in 0-index) of adjacent groups.
    In addition, a star topology layer connects the first qubit of every group (acting as local hubs) to a central hub
    (the first qubit of group 0) via fixed CZ gates, thereby boosting non-local global correlations.

    The implementation supports two modes:
      1. Disjoint encoding when enough qubits are available (n_qubits >= blocks * features_per_block).
      2. Sequential encoding when only features_per_block qubits are available (n_qubits == features_per_block).
         In this case, inter-group dual-link and star connectivity are approximated by using only the primary anchor,
         due to qubit reuse.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, alpha: float = 1.0) -> None:
        """
        Initialize the Star-Enhanced Dual-Link Chain RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of groups to partition the input features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
            alpha (float, optional): Fixed scaling parameter for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Star-Enhanced Dual-Link Chain RY Feature Map.

        The circuit applies the following operations:
          1. Partition the 80-dimensional input into 8 groups (blocks) of 10 features each.
          2. For each group, encode each feature on a qubit with an RY rotation of angle π * α * x[i].
          3. Within each group, apply cyclic entanglement using CZ gates in a ring configuration.
          4. For adjacent groups (groups 0 to 6), apply inter-group dual-link connectivity:
             - Primary anchor: CZ between the last qubit of group g and the first qubit of group g+1.
             - Secondary anchor: CZ between the central qubits (5th qubits, i.e. index 4) of groups g and g+1.
          5. Apply a star topology entanglement layer that connects the first qubit of every group (groups 1 to 7)
             to the central hub (first qubit of group 0).

        In the case where only features_per_block qubits are available (sequential encoding), the circuit reuses the
        same qubits for every group. In this case, only the primary anchor connectivity (last-to-first qubit) is applied
        between groups, as dual-link and star connectivity cannot be directly implemented with qubit reuse.

        Args:
            x (np.ndarray): Input feature vector of shape (blocks * features_per_block,), i.e., (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be of dimension {expected_dim}.")

        # Disjoint encoding: use separate qubits for each group if available
        if self.n_qubits >= self.blocks * self.features_per_block:
            # Encode each group on its own set of qubits
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                # Define qubit wires for the current group
                group_wires = list(range(start_index, start_index + self.features_per_block))

                # Encode features using RY rotations with angle = π * α * x
                for i, wire in enumerate(group_wires):
                    feature_index: int = start_index + i
                    angle: float = np.pi * self.alpha * x[feature_index]
                    qml.RY(phi=angle, wires=[wire])

                # Apply cyclic entanglement within the group (ring topology)
                for i in range(self.features_per_block):
                    qml.CZ(wires=[group_wires[i], group_wires[(i + 1) % self.features_per_block]])

            # Apply inter-group dual-link connectivity between adjacent groups (groups 0 to blocks-2)
            for g in range(self.blocks - 1):
                # Primary anchor: last qubit of group g to first qubit of group g+1
                wire_last_current: int = g * self.features_per_block + (self.features_per_block - 1)  # index 9
                wire_first_next: int = (g + 1) * self.features_per_block  # index 0 of next group
                qml.CZ(wires=[wire_last_current, wire_first_next])

                # Secondary anchor: central qubits (5th qubit in 1-indexing corresponds to index 4 in 0-indexing)
                wire_center_current: int = g * self.features_per_block + 4
                wire_center_next: int = (g + 1) * self.features_per_block + 4
                qml.CZ(wires=[wire_center_current, wire_center_next])

            # Apply star topology connectivity: connect the first qubit of each group (groups 1 to blocks-1) to the hub (first qubit of group 0)
            for g in range(1, self.blocks):
                hub_wire: int = 0  # first qubit of group 0
                group_first_wire: int = g * self.features_per_block  # first qubit of group g
                qml.CZ(wires=[hub_wire, group_first_wire])

        # Sequential encoding: reuse the same qubits for every group when only features_per_block qubits are available
        elif self.n_qubits == self.features_per_block:
            # Encode the first group
            for i in range(self.n_qubits):
                angle: float = np.pi * self.alpha * x[i]
                qml.RY(phi=angle, wires=[i])
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])

            # Process subsequent groups sequentially
            for g in range(1, self.blocks):
                # Apply primary inter-group anchor: connect last qubit to first qubit
                qml.CZ(wires=[self.n_qubits - 1, 0])
                
                # Note: In sequential encoding, dual-link (central anchor) and star connectivity are omitted
                # due to qubit reuse limitations.

                group_start: int = g * self.features_per_block
                for i in range(self.n_qubits):
                    angle: float = np.pi * self.alpha * x[group_start + i]
                    qml.RY(phi=angle, wires=[i])
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
        else:
            raise ValueError(f"For sequential encoding, n_qubits must equal features_per_block ({self.features_per_block}), "
                             f"or disjoint encoding, n_qubits should be at least blocks * features_per_block ({self.blocks * self.features_per_block}).")

        return
