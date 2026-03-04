import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Dual-Axis Rotations with Inter-Group Coupling feature map.

    This design partitions the 80-dimensional input data into 4 groups of 20 features each.
    In each group, every qubit (from a 10-qubit register) undergoes two rotations:
      - An RY rotation with an angle equal to β * π times one of the first 10 features in the group.
      - An RX rotation with an angle equal to β * π times one of the next 10 features in the group.
    Following the rotations, a cyclic CZ entanglement layer is applied among the 10 qubits in a ring topology.
    To facilitate inter-group information sharing, an additional entanglement layer is executed after each group (except the last),
    which applies a set of CZ gates between qubits in the first half and those in the second half of the register.
    Note: Although the ideal formulation would employ separate qubit registers for different groups, this implementation
    reuses the same 10 qubits to accommodate execution on a 10-qubit simulator.

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for the simulator).
        beta (float, optional): Scaling factor for the rotations. Default is 1.0.
    """

    def __init__(self, n_qubits: int, beta: float = 1.0) -> None:
        """
        Initialize the Hybrid Dual-Axis Rotations with Inter-Group Coupling feature map.

        Args:
            n_qubits (int): Number of qubits.
            beta (float, optional): Scaling factor for the rotation angles (default is 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The 80-dimensional input vector x is split into 4 groups (each of 20 features).
        In each group:
          - For each qubit i (i = 0,...,9):
              * Apply an RY rotation with angle = βπ * x[20*g + i].
              * Apply an RX rotation with angle = βπ * x[20*g + 10 + i].
          - Apply a cyclic intra-group entanglement layer with CZ gates connecting each qubit to its neighbor in a ring.
        Additionally, after each group (except the last), an inter-group entanglement layer is applied
        by coupling the first half of the qubits with the second half via CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        num_features: int = x.shape[0]
        if num_features % 20 != 0:
            raise ValueError("The number of features must be a multiple of 20.")

        n_groups: int = num_features // 20  # For 80 features, n_groups should be 4

        for g in range(n_groups):
            # For group g, the first 10 features determine the RY rotations
            # and the next 10 features determine the RX rotations
            for i in range(self.n_qubits):
                # Compute feature indices
                feature_index_ry: int = 20 * g + i
                feature_index_rx: int = 20 * g + 10 + i

                # Apply RY rotation with angle βπ * x
                angle_ry: float = self.beta * np.pi * x[feature_index_ry]
                qml.RY(phi=angle_ry, wires=[i])

                # Apply RX rotation with angle βπ * x
                angle_rx: float = self.beta * np.pi * x[feature_index_rx]
                qml.RX(phi=angle_rx, wires=[i])

            # Apply cyclic intra-group entanglement: CZ gates in a ring topology
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # Apply inter-group entanglement between consecutive groups
            # Since the simulator uses the same 10 qubits for all groups (data re-uploading),
            # we simulate inter-group coupling by applying CZ gates between pairs of qubits
            # in the first and second halves of the register.
            if g < n_groups - 1:
                half: int = self.n_qubits // 2
                for i in range(half):
                    partner: int = i + half
                    qml.CZ(wires=[i, partner])

        # End of feature map circuit
        return
