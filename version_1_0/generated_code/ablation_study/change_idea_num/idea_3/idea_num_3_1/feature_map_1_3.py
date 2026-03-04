import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class HybridPauliEncodingMap(BaseFeatureMap):
    """Hybrid Pauli Encoding Map.

    This feature map distributes 80 normalized features evenly across the available qubits so that each qubit encodes 8 features.
    For each qubit, an alternating sequence of fixed rotations is applied: starting with an R_y rotation (angle = π * feature),
    followed by an R_z rotation (angle = π * feature), and alternating thereafter. This alternating sequence helps preserve
    each feature's distinct contribution via the non-commutative nature of the rotations. After local encoding on each qubit,
    a global entangling layer is applied with all-to-all controlled-Z (CZ) gates to establish correlations across qubits.

    The circuit implements the following:
    |Φ(x)⟩ = U_CZ [ ⊗_{j=1}^{10} ( R_z(π x_{8j}) R_y(π x_{8j-1}) R_z(π x_{8j-2}) R_y(π x_{8j-3})
              R_z(π x_{8j-4}) R_y(π x_{8j-5}) R_z(π x_{8j-6}) R_y(π x_{8j-7}) ) ] |0⟩
    where the features for each qubit are taken in order such that for qubit j (with 1-indexing):
      Feature indices: 8j-7, 8j-6, 8j-5, 8j-4, 8j-3, 8j-2, 8j-1, 8j
    In 0-indexed Python, qubit i (i = 0,...,9) will encode features at positions 8*i to 8*i+7.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Hybrid Pauli Encoding Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the hybrid Pauli encoding map.

        The input vector x is assumed to be a one-dimensional NumPy array with 80 normalized features.
        These features are evenly distributed so that each qubit encodes 8 features.
        For each qubit, an alternating sequence of rotations is applied:
          R_y(π * x[8*i]), R_z(π * x[8*i+1]), R_y(π * x[8*i+2]), R_z(π * x[8*i+3]),
          R_y(π * x[8*i+4]), R_z(π * x[8*i+5]), R_y(π * x[8*i+6]), R_z(π * x[8*i+7]).
        After encoding the features, global entanglement is established through an all-to-all application of CZ gates.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        expected_length: int = self.n_qubits * 8
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector length must be {expected_length}, but got {len(x)}.")

        # Loop over each qubit and encode its corresponding 8 features using alternating rotations
        for qubit in range(self.n_qubits):
            offset: int = qubit * 8
            # Apply R_y followed by R_z alternately
            qml.RY(phi=np.pi * x[offset + 0], wires=qubit)
            qml.RZ(phi=np.pi * x[offset + 1], wires=qubit)
            qml.RY(phi=np.pi * x[offset + 2], wires=qubit)
            qml.RZ(phi=np.pi * x[offset + 3], wires=qubit)
            qml.RY(phi=np.pi * x[offset + 4], wires=qubit)
            qml.RZ(phi=np.pi * x[offset + 5], wires=qubit)
            qml.RY(phi=np.pi * x[offset + 6], wires=qubit)
            qml.RZ(phi=np.pi * x[offset + 7], wires=qubit)

        # Global entanglement: apply an all-to-all set of CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
