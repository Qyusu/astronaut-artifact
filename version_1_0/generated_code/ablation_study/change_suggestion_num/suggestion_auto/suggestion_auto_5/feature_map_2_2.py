import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GlobalBridgeEnhancedRYFeatureMap(BaseFeatureMap):
    """
    Global Bridge Enhanced RY Feature Map.

    This feature map encodes an 80-dimensional normalized input into a quantum circuit designed for 10 qubits.
    The input is segmented into 8 sequential groups of 10 features. In each group:
      - Each feature is encoded as an RY rotation on a qubit, using an angle of π times the feature value.
      - A cyclic entanglement is created by applying CZ gates between adjacent qubits in a ring topology.
    After processing all groups, a final global entanglement layer is applied where CZ gates are executed
    between every distinct pair of qubits (all-to-all entanglement).

    Args:
        n_qubits (int): Number of qubits. The design is independent of the qubit count, though it will be run on 10 qubits.
        reps (int, optional): Number of layers (groups) to apply. Default is 8.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Global Bridge Enhanced RY Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            reps (int, optional): Number of layers (groups). Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Global Bridge Enhanced RY Feature Map.

        The 80-dimensional input is split into groups where each group has a number of features equal to the number of qubits.
        For each group:
          - Apply RY rotations (angle = π * feature value) on all qubits.
          - Apply cyclic CZ entanglement in a ring: each qubit is entangled with its adjacent neighbor.
        After all groups are processed, use a global entanglement layer by applying CZ gates between every distinct pair of qubits.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Validate input dimension
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} cannot be evenly divided into groups of {self.n_qubits}.")

        num_groups = len(x) // self.n_qubits
        if num_groups != self.reps:
            raise ValueError(f"Expected {self.reps} groups based on reps, but got {num_groups} groups from input length.")

        # Process each group (layer)
        for group in range(num_groups):
            # Apply RY rotations for each qubit in the current group
            for qubit in range(self.n_qubits):
                feature_index = group * self.n_qubits + qubit
                angle = np.pi * float(x[feature_index])
                qml.RY(phi=angle, wires=[qubit])

            # Apply cyclic entanglement in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

        # Global entanglement layer: Apply CZ between every distinct pair of qubits (all-to-all connectivity)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
