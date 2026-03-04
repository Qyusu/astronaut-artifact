import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RoundRobinInterleavedEncodingFeatureMap(BaseFeatureMap):
    """Round-Robin Interleaved Encoding with Sequential Local and Global Entanglement Feature Map.

    This feature map performs the following steps:
      1. Round-robin encoding:
         - The 80-dimensional input is distributed across 10 qubits in a round-robin manner.
         - For each qubit i (0-indexed), the features x[i], x[i+10], x[i+20], …, x[i+70] are encoded.
         - Each feature is embedded with a fixed rotation gate whose angle is π multiplied by the feature value.
         - The rotation gates are applied in a cyclic order: Rx, Ry, Rz, Rx, Ry, Rz, Rx, Ry.

      2. Local entanglement:
         - A ring of CNOT gates connects adjacent qubits (with the last qubit connected to the first) to capture local interactions.

      3. Global entanglement:
         - CZ gates are applied between every pair of qubits, forming a complete graph to encode long-range correlations.

    Note: Although the design is independent of the number of qubits, it is intended to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Round-Robin Interleaved Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this feature map).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80  # Total number of input features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for Round-Robin Interleaved Encoding with Sequential Local and Global Entanglement.

        Operations performed:
          1. For each qubit i, encode features x[i + 10*j] for j = 0,...,7 using rotation gates.
             The rotation axes follow a cyclic order: Rx, Ry, Rz, Rx, Ry, Rz, Rx, Ry.
          2. Apply a local entanglement layer by connecting adjacent qubits in a ring using CNOT gates.
          3. Apply a global entanglement layer using CZ gates between every pair of qubits in the register.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")

        # Round-robin encoding: each qubit i encodes features x[i], x[i+10], ..., x[i+70]
        for qubit in range(self.n_qubits):
            for j in range(8):
                feature_index = qubit + 10 * j
                angle = np.pi * x[feature_index]
                # Determine rotation axis in cyclic order based on (j+1):
                # if (j+1) % 3 == 1 -> Rx; if (j+1) % 3 == 2 -> Ry; if (j+1) % 3 == 0 -> RZ
                axis_choice = (j + 1) % 3
                if axis_choice == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif axis_choice == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  
                    qml.RZ(phi=angle, wires=[qubit])

        # Local entanglement: create a ring of CNOT gates connecting adjacent qubits
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])

        # Global entanglement: apply CZ gates in a complete graph topology
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
