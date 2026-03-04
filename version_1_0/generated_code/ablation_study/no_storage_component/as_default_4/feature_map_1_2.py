import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class MultiAxisBlockEncodingFeatureMap(BaseFeatureMap):
    """
    Multi-Axis Block Encoding Feature Map

    This quantum feature map partitions an 80-dimensional input vector into four blocks (layers),
    each containing 20 features. In each layer, the 10 qubits are addressed in parallel. For each qubit:
      - An R_z rotation is applied with an angle computed as scaling * feature_1
      - An R_x rotation is applied with an angle computed as scaling * feature_2

    The features for a given qubit 'q' in a given layer 'l' (0-indexed) are taken as follows:
      feature_1 index = 2*(l*10 + q)
      feature_2 index = 2*(l*10 + q) + 1

    After applying the rotations in each layer, a global entangling operation is performed using a ring
    of Controlled-Z (CZ) gates connecting adjacent qubits in a circular manner. Specifically,
    CZ gates are applied between qubits 0 and 1, 1 and 2, …, 8 and 9, and finally between qubit 9 and 0.

    The final state |Φ(x)⟩ is used to compute the quantum kernel K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Default parameters:
      - n_qubits: 10
      - layers: 4 (since 4 layers * 2 * 10 features per layer = 80 features total)
      - scaling: π
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4, scaling: float = np.pi) -> None:
        """
        Initialize the Multi-Axis Block Encoding Feature Map.

        Args:
            n_qubits (int): Number of qubits to be used. Default is 10.
            layers (int): Number of layers (blocks). Each layer utilizes 2*n_qubits features. Default is 4.
            scaling (float): Non-trainable scaling constant for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit of the Multi-Axis Block Encoding Feature Map.

        The input vector x is expected to have a length of 2 * n_qubits * layers (i.e. 80 if n_qubits=10 and layers=4).
        The circuit processes the data in four layers. In each layer, for each qubit:
          - An R_z gate is applied with angle = scaling * x_feature (the first feature for that qubit),
          - An R_x gate is applied with angle = scaling * x_feature (the second feature for that qubit).
        After these rotations, a global entangling layer is executed using a ring of CZ gates connecting
        adjacent qubits (with a wrap-around from the last qubit to the first).

        Args:
            x (np.ndarray): Input data array with shape (2 * n_qubits * layers,). For default parameters, shape is (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = 2 * self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each layer
        for layer in range(self.layers):
            # Each layer uses 2*n_qubits features
            base_index = layer * (2 * self.n_qubits)
            for qubit in range(self.n_qubits):
                # Determine indices for the two features corresponding to this qubit in the current layer
                index_rz = base_index + 2 * qubit
                index_rx = base_index + 2 * qubit + 1

                theta_rz = self.scaling * float(x[index_rz])
                theta_rx = self.scaling * float(x[index_rx])

                # Apply R_z rotation followed by R_x rotation
                qml.RZ(phi=theta_rz, wires=[qubit])
                qml.RX(phi=theta_rx, wires=[qubit])

            # Apply a global entangling layer: ring of CZ gates
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Wrap-around entanglement between the last and the first qubit
            qml.CZ(wires=[self.n_qubits - 1, 0])
