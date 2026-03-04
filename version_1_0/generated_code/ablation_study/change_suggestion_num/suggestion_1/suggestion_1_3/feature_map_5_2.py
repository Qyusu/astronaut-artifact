import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Amplified Unified Scaling Dual Alternating with Enhanced Global Correlation Feature Map.

    This feature map splits the 80-dimensional PCA-MNIST input into 10 groups of 8 features each, with each group
    encoded on a dedicated qubit. It applies the following sequence of operations:

      1. First Encoding Layer:
         For each qubit, for every feature in its segment, apply an R_y rotation followed by an R_z rotation with
         a scaling factor of π. That is, the rotation angles are computed as π * x, amplifying the phase encoding.

      2. Ring Entanglement Layer (U_ring):
         Apply controlled-Z (CZ) gates between each qubit and its immediate neighbor in a cyclic arrangement,
         connecting qubit j with qubit (j+1) mod n_qubits.

      3. Second Encoding Layer:
         For each qubit, again for every feature in its segment, apply the rotations in the reversed order (R_z
         followed by R_y) using the same π scaling, thereby forming a complementary phase profile.

      4. Cross Entanglement Layer (U_cross):
         For qubits that are diametrically opposed in a 10-qubit system (i.e., qubits 0-4 with qubits 5-9),
         apply CZ gates to capture enhanced global correlations.

    The overall circuit executes:

      |0⟩^(⊗n) → [First Encoding] → [Ring Entanglement] → [Second Encoding] → [Cross Entanglement]

    Note: Although the design does not depend on the number of qubits, the input vector x is assumed to have a size
    that is divisible by the number of qubits. For an 80-dimensional input with 10 qubits, each qubit encodes 8 features.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Amplified Unified Scaling Dual Alternating with Enhanced Global Correlation feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            scale (float, optional): Scaling factor for the rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scale = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Amplified Unified Scaling Dual Alternating with Enhanced Global Correlation feature map.

        The circuit applies the following operations:
          1. First Encoding Layer: For each qubit, apply R_y followed by R_z rotations with angles π*x for each feature in the corresponding segment.
          2. Ring Entanglement Layer: Connect each qubit to its neighbor in a ring topology via CZ gates.
          3. Second Encoding Layer: For each qubit, apply R_z followed by R_y rotations with the same π scaling for each feature.
          4. Cross Entanglement Layer: Connect diametrically opposed qubits via CZ gates (requires an even number of qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # --- First Encoding Layer: R_y then R_z with scaling factor π ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length : (qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.scale * feature, wires=[qubit])
                qml.RZ(phi=self.scale * feature, wires=[qubit])

        # --- Ring Entanglement Layer (U_ring): Apply CZ between adjacent qubits in a cyclic manner ---
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Layer: R_z then R_y with scaling factor π ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length : (qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.scale * feature, wires=[qubit])
                qml.RY(phi=self.scale * feature, wires=[qubit])

        # --- Cross Entanglement Layer (U_cross): Connect diametrically opposed qubits ---
        if self.n_qubits % 2 != 0:
            raise ValueError("The cross entanglement layer requires an even number of qubits.")
        half = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
