import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DirectNonOverlappingCyclicEncodingFeatureMap(BaseFeatureMap):
    """Direct Non-Overlapping Cyclic Encoding with Global Entanglement feature map.

    This feature map implements the following steps:
      1. Data encoding:
         - The 80-dimensional input is directly divided among 10 qubits, with each qubit receiving 8 unique features.
         - For each qubit q (0-indexed), the assigned features are taken directly as:
               features = x[8*q : 8*q+8]
         - Each feature is encoded by applying a fixed rotation gate with an angle equal to π multiplied by the feature value.
         - The rotation gates follow a cyclic order: Rx, Ry, Rz, Rx, Ry, Rz, Rx, Ry for the 1st through 8th features respectively, where
               if (j+1) mod 3 == 1 : Rx
               if (j+1) mod 3 == 2 : Ry
               if (j+1) mod 3 == 0 : Rz
      
      2. Global entanglement:
         - A complete graph of CZ gates is applied over all pairs of qubits, fully entangling the register.

    Note: Although the design itself does not depend on the number of qubits, it is intended to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Direct Non-Overlapping Cyclic Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this feature map).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80  # The input has 80 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for Direct Non-Overlapping Cyclic Encoding with Global Entanglement.

        The circuit performs the following operations:
          1. For each qubit, encode 8 features by applying fixed rotations with angles π * x_value.
             The rotation axis is determined by the cyclic order: Rx, Ry, Rz, Rx, Ry, Rz, Rx, Ry.
          2. Apply a global entanglement layer by applying CZ gates on every pair of qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")
        
        # Directly divide the 80 features among the qubits (8 features per qubit)
        for qubit in range(self.n_qubits):
            start_index = qubit * 8
            # Encode 8 features using a cyclic order of rotation gates
            for j in range(8):
                angle = np.pi * x[start_index + j]
                mod_val = (j + 1) % 3
                if mod_val == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif mod_val == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  # mod_val == 0: corresponds to j+1 divisible by 3
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Global entanglement: Apply CZ gates between every pair of qubits (complete graph)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
