import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Triple-Stage Alternating with Rₓ Supplementary Encoding Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 10 groups of 8 features each, where each group is encoded on a distinct qubit.

    The circuit implements the following sequence of operations:
      1. U_first (First Encoding Layer): For each qubit, for each feature in its segment, apply an R_y rotation with angle π*x followed by an R_z rotation with angle (π/2)*x.
      2. U_ring (Ring Entanglement Layer): Entangle adjacent qubits by applying controlled-Z (CZ) gates in a ring topology.
      3. U_second (Second Encoding Layer): For each qubit, for each feature in its segment, apply an R_z rotation with angle (π/2)*x followed by an R_y rotation with angle π*x.
      4. U_extra (Extra Supplementary Encoding Layer): For each qubit, for each feature in its segment, apply an R_x rotation with angle (π/3)*x followed by an R_y rotation with angle (π/4)*x.
      5. U_cross (Cross Entanglement Layer): For an even number of qubits, entangle diametrically opposed qubits by applying CZ gates between qubit i and qubit i + (n_qubits/2) (with appropriate modulo indexing).

    The resultant quantum state integrates both local and global feature correlations, providing an enriched and non-trainable representation of the input data.
    """

    def __init__(self, n_qubits: int) -> None:
        """
        Initialize the Triple-Stage Alternating with Rₓ Supplementary Encoding Feature Map.

        Args:
            n_qubits (int): Number of qubits. The input feature dimension must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Triple-Stage Alternating with Rₓ Supplementary Encoding Feature Map.

        The input vector x (of shape (80,)) is divided into n_qubits segments. The circuit applies a sequence of encoding and entanglement layers:
            1. U_first: For each qubit, apply R_y(π * x) then R_z((π/2) * x) for each feature in its segment.
            2. U_ring: Apply CZ gates between each qubit and its adjacent qubit to establish local correlations.
            3. U_second: For each qubit, apply R_z((π/2) * x) then R_y(π * x) for each feature in its segment.
            4. U_extra: For each qubit, apply R_x((π/3) * x) then R_y((π/4) * x) for each feature in its segment.
            5. U_cross: For even number of qubits, apply CZ gates between diametrically opposed qubits.

        Args:
            x (np.ndarray): Input feature vector of dimension (80,).
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # --- U_first: First Encoding Layer ---
        # For each qubit, apply individual feature encodings using R_y followed by R_z rotations.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=np.pi * feature, wires=[qubit])
                qml.RZ(phi=(np.pi / 2) * feature, wires=[qubit])

        # --- U_ring: Ring Entanglement Layer ---
        # Connect each qubit to its adjacent neighbor in a ring topology using CZ gates.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- U_second: Second Encoding Layer ---
        # Apply a complementary encoding by reversing the rotation order: R_z then R_y.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=(np.pi / 2) * feature, wires=[qubit])
                qml.RY(phi=np.pi * feature, wires=[qubit])

        # --- U_extra: Extra Supplementary Encoding Layer ---
        # Introduce additional phase shifts using R_x and R_y rotations with distinct scaling factors.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RX(phi=(np.pi / 3) * feature, wires=[qubit])
                qml.RY(phi=(np.pi / 4) * feature, wires=[qubit])

        # --- U_cross: Cross Entanglement Layer ---
        # For an even number of qubits, connect diametrically opposed qubits using CZ gates.
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])
        # For odd n_qubits, an alternative cross entanglement strategy can be implemented if required.
