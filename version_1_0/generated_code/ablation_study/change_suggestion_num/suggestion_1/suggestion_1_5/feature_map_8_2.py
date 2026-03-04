import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    QFT-Enhanced Chain-Star Hybrid RY Feature Map

    This feature map encodes 80 PCA-reduced features partitioned into 8 groups of 10 features each.
    Each feature is embedded on a qubit using a fixed RY rotation with an angle equal to (rotation_scale * x), where
    the default scaling factor is π (which can be pre-calibrated for optimal sensitivity).
    Within each group, a cyclic arrangement of CZ gates provides intra-group entanglement.
    For the disjoint encoding (when enough qubits are available, i.e. 80 or more), inter-group connectivity is established
    via two mechanisms:
      - Chain connectivity: coupling the last qubit of one group to the first qubit of the next group.
      - Star connectivity: linking the first qubit of group 0 (acting as a central hub) to the first qubit of every other group.
    A Quantum Fourier Transform (QFT) is then applied on the hub qubits (first qubit of each group) to capture global,
    frequency-domain correlations.

    In the sequential encoding scenario (when only 10 qubits are available), groups are processed sequentially on the same
    qubits. In this case, only chain connectivity is emulated between groups, while star connectivity and the QFT layer
    are omitted due to qubit reuse.
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, rotation_scale: float = np.pi) -> None:
        """
        Initialize the QFT-Enhanced Chain-Star Hybrid RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of feature groups. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
            rotation_scale (float, optional): Scaling factor for RY rotations. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.rotation_scale: float = rotation_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the QFT-Enhanced Chain-Star Hybrid RY Feature Map.

        The circuit performs the following operations:
          1. Partition the 80 input features into 8 groups of 10 features each.
          2. For each group, encode each feature via an RY rotation with angle (rotation_scale * x_i) on a designated qubit,
             then apply cyclic (ring) entanglement within the group using CZ gates.
          3. In the disjoint encoding scenario (n_qubits ≥ 80):
             - Apply chain connectivity by linking the last qubit of group g with the first qubit of group g+1.
             - Apply star connectivity by linking the first qubit of group 0 (hub) with the first qubit of groups 1 to 7.
             - Apply a Quantum Fourier Transform (QFT) on the hub qubits (first qubit from each group) to aggregate global correlations.
          4. In the sequential encoding scenario (n_qubits == 10):
             - Process the first group on the available qubits.
             - For each subsequent group, first apply a CZ gate between the last and first qubits (emulating chain connectivity),
               then re-encode the group features and apply cyclic entanglement.
             - Note: Star connectivity and the QFT layer are omitted in sequential mode due to qubit reuse.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must have dimension {expected_dim}.")

        # Disjoint encoding: when enough qubits are available (>= 80 qubits)
        if self.n_qubits >= expected_dim:
            # Process each group independently
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                group_wires = list(range(start_index, start_index + self.features_per_block))

                # Encode each feature in the group using an RY rotation
                for i in range(self.features_per_block):
                    angle: float = self.rotation_scale * x[start_index + i]
                    qml.RY(phi=angle, wires=[group_wires[i]])

                # Apply cyclic entanglement within the group via CZ gates
                for i in range(self.features_per_block):
                    qml.CZ(wires=[group_wires[i], group_wires[(i + 1) % self.features_per_block]])

            # Inter-group chain connectivity: link last qubit of group g to first qubit of group g+1
            for g in range(self.blocks - 1):
                wire_last = g * self.features_per_block + (self.features_per_block - 1)
                wire_first = (g + 1) * self.features_per_block
                qml.CZ(wires=[wire_last, wire_first])

            # Inter-group star connectivity: link the first qubit of group 0 (hub) with the first qubit of groups 1 to 7
            hub_wire = 0  # first qubit of group 0 acts as the hub
            for g in range(1, self.blocks):
                group_first_wire = g * self.features_per_block
                qml.CZ(wires=[hub_wire, group_first_wire])

            # Apply a Quantum Fourier Transform (QFT) on the hub qubits (first qubit from each group)
            hub_wires = [g * self.features_per_block for g in range(self.blocks)]
            qml.QFT(wires=hub_wires)

        # Sequential encoding: when only 10 qubits are available
        elif self.n_qubits == self.features_per_block:
            # Process the first group
            for i in range(self.features_per_block):
                angle: float = self.rotation_scale * x[i]
                qml.RY(phi=angle, wires=[i])
            for i in range(self.features_per_block):
                qml.CZ(wires=[i, (i + 1) % self.features_per_block])

            # Process subsequent groups sequentially on the same qubits
            for g in range(1, self.blocks):
                # Emulate chain connectivity: link the last qubit to the first qubit
                qml.CZ(wires=[self.features_per_block - 1, 0])

                start_index: int = g * self.features_per_block
                for i in range(self.features_per_block):
                    angle: float = self.rotation_scale * x[start_index + i]
                    qml.RY(phi=angle, wires=[i])
                for i in range(self.features_per_block):
                    qml.CZ(wires=[i, (i + 1) % self.features_per_block])

            # Note: In sequential mode, star connectivity and the QFT layer are omitted due to qubit reuse.
        else:
            raise ValueError(
                f"Unsupported qubit configuration: For sequential encoding, n_qubits must equal {self.features_per_block}, "
                f"or disjoint encoding, n_qubits should be at least {expected_dim}."
            )

        return
