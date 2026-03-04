import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Chain & Star Combined RY Feature Map

    This feature map encodes 80 PCA-reduced features split into 8 sequential groups of 10 features each.
    Within each group, every feature is embedded onto a qubit via an RY rotation with an angle of π * x.
    A cyclic entanglement is applied within each group using CZ gates arranged in a ring to capture local correlations.
    For inter-group connectivity, a chain linkage is implemented by applying a CZ gate between the last qubit of one
    group and the first qubit of the next group. Additionally, a global star entanglement layer connects the first
    qubit of each group (with group 0 acting as the hub) via CZ gates, facilitating non-local correlations.

    The implementation supports two modes:
      - Disjoint encoding: when enough qubits are available (n_qubits >= 80).
      - Sequential encoding: when only 10 qubits are available (n_qubits == 10), in which case qubit reuse is employed
        and only chain connectivity is applied between groups (star connectivity is omitted due to reuse constraints).
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10) -> None:
        """
        Initialize the Chain & Star Combined RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of groups to partition the input features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Chain & Star Combined RY Feature Map.

        The circuit performs the following operations:
          1. The 80-dimensional input vector is divided into 8 groups of 10 features each.
          2. For each group, each feature is encoded on a qubit via an RY rotation with an angle of π * x_ij.
          3. Within each group, a cyclic (ring) entanglement using CZ gates is applied among the qubits.
          4. Inter-group chain connectivity is established by applying a CZ gate between the last qubit of one group
             and the first qubit of the subsequent group.
          5. A star entanglement layer further connects the first qubit of each group (for groups 1 to 7) to the hub
             (the first qubit of group 0) to integrate global correlations.

        When only 10 qubits are available (sequential encoding), the same set of qubits is reused for each group,
        and only the primary chain connectivity (last-to-first qubit) is implemented between groups.

        Args:
            x (np.ndarray): Input feature vector of shape (blocks * features_per_block,), i.e. (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be of dimension {expected_dim}.")

        # Disjoint encoding: each group uses its own unique set of qubits if available
        if self.n_qubits >= expected_dim:
            # Process each group separately
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                # Define wires for the current group
                group_wires = list(range(start_index, start_index + self.features_per_block))

                # Encode features using RY rotations: angle = π * x
                for i in range(self.features_per_block):
                    angle: float = np.pi * x[start_index + i]
                    qml.RY(phi=angle, wires=[group_wires[i]])

                # Apply cyclic (ring) entanglement within the group using CZ gates
                for i in range(self.features_per_block):
                    qml.CZ(wires=[group_wires[i], group_wires[(i + 1) % self.features_per_block]])

            # Chain-linked inter-group connectivity: connect last qubit of group g to first qubit of group g+1
            for g in range(self.blocks - 1):
                wire_last_current: int = g * self.features_per_block + self.features_per_block - 1
                wire_first_next: int = (g + 1) * self.features_per_block
                qml.CZ(wires=[wire_last_current, wire_first_next])

            # Star global entanglement: connect the first qubit of each group (g >= 1) to the hub (first qubit of group 0)
            for g in range(1, self.blocks):
                hub_wire: int = 0  # first qubit of group 0 acts as central hub
                group_first_wire: int = g * self.features_per_block
                qml.CZ(wires=[hub_wire, group_first_wire])

        # Sequential encoding: reuse the same set of qubits for each group when only 10 qubits are available
        elif self.n_qubits == self.features_per_block:
            # Process the first group on the available qubits
            for i in range(self.features_per_block):
                angle: float = np.pi * x[i]
                qml.RY(phi=angle, wires=[i])
            for i in range(self.features_per_block):
                qml.CZ(wires=[i, (i + 1) % self.features_per_block])

            # Process subsequent groups sequentially
            for g in range(1, self.blocks):
                # Apply inter-group chain connectivity: connect last qubit to the first qubit
                qml.CZ(wires=[self.features_per_block - 1, 0])

                start_index: int = g * self.features_per_block
                for i in range(self.features_per_block):
                    angle: float = np.pi * x[start_index + i]
                    qml.RY(phi=angle, wires=[i])
                for i in range(self.features_per_block):
                    qml.CZ(wires=[i, (i + 1) % self.features_per_block])
                # Note: In sequential encoding, the star connectivity is not applied due to qubit reuse.
        else:
            raise ValueError(
                f"Unsupported configuration for n_qubits. For sequential encoding, n_qubits must equal features_per_block ({self.features_per_block}), "
                f"or disjoint encoding, n_qubits should be at least {expected_dim}."
            )

        return
