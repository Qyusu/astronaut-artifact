import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Seed feature map class implementing the Bi-Layer Alternating Rotation with Ring-Star Entanglement.

    This feature map encodes an 80-dimensional input (obtained by PCA reduction of MNIST data) into a 10-qubit quantum state.
    The input is partitioned into 10 segments, each with 8 features, with every segment assigned to a dedicated qubit.

    The circuit applies the following steps:
      1. Lower Encoding Layer:
         For each qubit, apply, for every feature in its segment, a RY rotation with angle π×feature followed by a RZ rotation with angle (π/2)×feature.
      2. Ring Entanglement Layer (U_ring):
         Apply Controlled-Z (CZ) gates between each qubit and its cyclic neighbor to capture local correlations.
      3. Upper Encoding Layer:
         For each qubit, apply a second encoding layer with reversed rotation order (first RZ then RY) on the same features,
         but with a slight rescaling of the rotation angles to fine-tune interference patterns.
      4. Star Entanglement Layer (U_star):
         Connect a designated hub qubit (here chosen as qubit 0) to all other qubits using CZ gates to induce global correlations.

    Note: Although the design principle does not depend on the number of qubits, the input (of 80 features) is assumed to be divided equally
    among the qubits. Therefore, for proper operation, the number of qubits should be a divisor of 80. In our intended execution, the simulator
    uses 10 qubits (10 segments of 8 features each).
    """

    def __init__(self, n_qubits: int, rescale: float = 0.95) -> None:
        """
        Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits.
            rescale (float): Rescaling factor for the rotation angles in the second encoding layer. Default is 0.95.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rescale: float = rescale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create quantum circuit of the feature map.

        The 80-dimensional input data is partitioned into equal segments for each qubit.
        For each qubit, the following operations are performed:
          - Lower Encoding: Apply RY(π×x) followed by RZ((π/2)×x) for each feature in the segment.
          - Ring Entanglement: Apply CZ between each qubit and its cyclic neighbor.
          - Upper Encoding: Apply RZ (with rescaled angle (π/2)×x) followed by RY (with rescaled angle π×x) for each feature in the segment.
          - Star Entanglement: Connect a hub qubit (qubit 0) to all others using CZ.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"The input vector length {total_features} is not divisible by the number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # ----- Lower Encoding Layer -----
        # For each qubit, encode the corresponding segment of features using RY then RZ rotations.
        for qubit in range(self.n_qubits):
            # Extract the segment of 8 features for the current qubit
            feature_segment = x[qubit * segment_length : (qubit + 1) * segment_length]
            for feature in feature_segment:
                # Apply RY rotation with angle π * feature
                qml.RY(phi=np.pi * feature, wires=[qubit])
                # Apply RZ rotation with angle (π/2) * feature
                qml.RZ(phi=(np.pi / 2) * feature, wires=[qubit])

        # ----- Ring Entanglement Layer -----
        # Apply CZ gates between each qubit and its cyclic neighbor
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # ----- Upper Encoding Layer -----
        # Apply a second encoding with reversed rotation order and slight rescaling
        for qubit in range(self.n_qubits):
            feature_segment = x[qubit * segment_length : (qubit + 1) * segment_length]
            for feature in feature_segment:
                # First apply RZ rotation with rescaled angle (π/2) * feature
                qml.RZ(phi=self.rescale * ((np.pi / 2) * feature), wires=[qubit])
                # Then apply RY rotation with rescaled angle π * feature
                qml.RY(phi=self.rescale * (np.pi * feature), wires=[qubit])

        # ----- Star Entanglement Layer -----
        # Choose a hub qubit (here qubit 0) and entangle it with all other qubits using CZ gates
        hub: int = 0
        for qubit in range(self.n_qubits):
            if qubit != hub:
                qml.CZ(wires=[hub, qubit])
