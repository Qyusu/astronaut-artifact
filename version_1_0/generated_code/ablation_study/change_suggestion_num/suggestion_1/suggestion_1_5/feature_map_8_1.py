import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    QFT-Enhanced Dual-Link Star RY Feature Map

    This feature map encodes 80 PCA-reduced features split into 8 sequential groups of 10 features each.
    Within each group, every feature is embedded onto a qubit via an RY rotation (angle = π * feature_value), and
    the qubits are entangled in a cyclic ring with CZ gates to capture local correlations.
    For inter-group connectivity, a dual-link chain is employed: for every adjacent group pair, a CZ gate
    connects the last qubit of the current group with the first qubit of the next group, and a second CZ gate
    connects their central (5th) qubits. Finally, a Quantum Fourier Transform (QFT) is applied to the set of
    representative qubits (the first qubit from each group) to aggregate global correlations.

    NOTE:
      - This design assumes a disjoint encoding using 80 qubits when available. 
      - When using a 10-qubit simulator (sequential encoding), the circuit reuses the same 10 qubits for each group,
        and due to this reuse, the dual-link connectivity and the QFT layer are omitted.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10) -> None:
        """
        Initialize the QFT-Enhanced Dual-Link Star RY Feature Map.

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
        Construct the quantum circuit for the QFT-Enhanced Dual-Link Star RY Feature Map.

        The circuit performs the following operations when 80 or more qubits are available:
          1. Divide the 80-dimensional input vector into 8 groups (blocks) of 10 features each.
          2. For each group, encode every feature using an RY rotation with angle π * x_i on distinct qubits,
             then entangle the qubits in a cyclic ring with CZ gates.
          3. For adjacent groups (g and g+1), apply two CZ gates: one linking the last qubit of group g
             to the first qubit of group g+1 (chain link), and another linking the central (5th) qubits of both groups.
          4. Finally, apply the Quantum Fourier Transform (QFT) on the representative qubits (the first qubit
             of each group) to capture global correlations.

        If only 10 qubits are available (sequential encoding), the circuit processes each group sequentially on
        the same qubits. In this mode, due to qubit reuse, the dual-link connectivity and the QFT layer are omitted.

        Args:
            x (np.ndarray): Input feature vector of shape (blocks * features_per_block,), i.e. (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must have dimension {expected_dim}.")

        # Disjoint encoding when enough qubits are available
        if self.n_qubits >= expected_dim:
            # Process each block independently
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                # Assign unique qubits for current block
                group_wires = list(range(start_index, start_index + self.features_per_block))

                # Encode features: RY rotation by π * feature_value
                for i in range(self.features_per_block):
                    angle: float = np.pi * x[start_index + i]
                    qml.RY(phi=angle, wires=group_wires[i])

                # Apply cyclic (ring) entanglement within the block using CZ gates
                for i in range(self.features_per_block):
                    qml.CZ(wires=[group_wires[i], group_wires[(i + 1) % self.features_per_block]])

            # Apply dual-link inter-group connectivity
            for g in range(self.blocks - 1):
                # Chain link: Connect last qubit of group g to first qubit of group g+1
                wire_last: int = g * self.features_per_block + self.features_per_block - 1
                wire_first: int = (g + 1) * self.features_per_block
                qml.CZ(wires=[wire_last, wire_first])

                # Dual link: Connect the central (5th) qubit of group g to the central qubit of group g+1
                # Note: In 0-indexing, the 5th qubit is at index 4
                wire_central_current: int = g * self.features_per_block + 4
                wire_central_next: int = (g + 1) * self.features_per_block + 4
                qml.CZ(wires=[wire_central_current, wire_central_next])

            # Apply the Quantum Fourier Transform (QFT) on the representative qubits of each block
            rep_wires = [g * self.features_per_block for g in range(self.blocks)]
            qml.templates.QFT(wires=rep_wires)

        # Sequential encoding when only 10 qubits are available
        elif self.n_qubits == self.features_per_block:
            # Process the first block on the available qubits
            for i in range(self.features_per_block):
                angle: float = np.pi * x[i]
                qml.RY(phi=angle, wires=i)
            for i in range(self.features_per_block):
                qml.CZ(wires=[i, (i + 1) % self.features_per_block])

            # Process subsequent blocks sequentially on the same qubits
            # In sequential encoding, dual-link connectivity and the QFT layer are omitted due to qubit reuse
            for g in range(1, self.blocks):
                # Chain connectivity between blocks: link last qubit to first qubit
                qml.CZ(wires=[self.features_per_block - 1, 0])

                start_index: int = g * self.features_per_block
                # Encode features for the current block
                for i in range(self.features_per_block):
                    angle: float = np.pi * x[start_index + i]
                    qml.RY(phi=angle, wires=i)

                # Apply cyclic entanglement within the block
                for i in range(self.features_per_block):
                    qml.CZ(wires=[i, (i + 1) % self.features_per_block])

            # Note: In sequential encoding mode, the QFT layer is not applied because only one set of qubits is used.
        else:
            raise ValueError(
                f"Unsupported configuration for n_qubits. For sequential encoding, n_qubits must equal features_per_block ({self.features_per_block}), "
                f"or disjoint encoding, n_qubits should be at least {expected_dim}."
            )

        return