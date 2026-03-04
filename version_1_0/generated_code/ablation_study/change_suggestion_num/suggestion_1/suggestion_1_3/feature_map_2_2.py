import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Seed feature map class implementing the Hybrid Cross-Connected Alternating Map.

    This feature map encodes an 80-dimensional (PCA-reduced MNIST) input into a quantum state across n_qubits.
    The 80 features are divided into n_qubits segments (each of equal length) and each segment is mapped to one qubit.

    The circuit applies the following steps:
    1. First (Lower) Encoding Layer:
       For each qubit, for each feature in its segment, apply a Ry rotation with angle π * feature
       followed by a Rz rotation with angle (π/2) * feature. This preserves individual contributions.
    2. Hybrid Entanglement Layer (U_hybrid):
       Apply controlled-Z gates to entangle both adjacent (neighbors) and next-nearest neighbor qubits.
       This leverages the hardware connectivity to mitigate swap overheads and noise.
    3. Second (Upper) Encoding Layer:
       For each qubit, for each feature in its segment, apply a reversed sequence of rotations:
       first Rz (angle (π/2) * feature) and then Ry (angle π * feature), thereby enriching the state
       with a complementary nonlinear transformation.
    4. Cross Entanglement Layer (U_cross):
       Connect qubits positioned diametrically in the n_qubit arrangement by applying controlled-Z gates
       between qubit i and qubit (i + n_qubits/2) mod n_qubits (for even n_qubits) to instill strong global correlations.

    Note:
      - Although the design is not dependent on the number of qubits, it assumes the input dimension is divisible by n_qubits.
      - In our intended execution, n_qubits will be 10 (i.e., 10 groups of 8 features from an 80-dim input).
    """

    def __init__(self, n_qubits: int) -> None:
        """
        Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits. The input dimension must be divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Cross-Connected Alternating Map.

        The input x (of shape (80,)) is divided into n_qubits segments. For each qubit:
          - Lower Encoding: Apply Ry(π * feature) then Rz((π/2) * feature) for each feature in its segment.
          - Hybrid Entanglement: Apply CZ gates between adjacent and next-nearest neighbor qubits.
          - Upper Encoding: Apply Rz((π/2) * feature) then Ry(π * feature) for each feature in its segment.
          - Cross Entanglement: For even n_qubits, connect qubit i and qubit (i + n_qubits/2) mod n_qubits by a CZ gate.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input vector length {total_features} is not divisible by the number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # ----- First (Lower) Encoding Layer -----
        # For each qubit, encode its segment with Ry followed by Rz rotations.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length: (qubit + 1) * segment_length]
            for feature in segment:
                # Apply Ry rotation with angle π * feature
                qml.RY(phi=np.pi * feature, wires=[qubit])
                # Follow with Rz rotation with angle (π/2) * feature
                qml.RZ(phi=(np.pi / 2) * feature, wires=[qubit])

        # ----- Hybrid Entanglement Layer (U_hybrid) -----
        # Entangle adjacent and next-nearest neighbor qubits using CZ gates.
        hybrid_pairs = set()
        for i in range(self.n_qubits):
            for offset in [1, 2]:
                j = (i + offset) % self.n_qubits
                # Create an ordered tuple to avoid duplicate gate applications
                pair = tuple(sorted((i, j)))
                hybrid_pairs.add(pair)
        for pair in hybrid_pairs:
            qml.CZ(wires=[pair[0], pair[1]])

        # ----- Second (Upper) Encoding Layer -----
        # For each qubit, apply reversed rotations: first Rz then Ry.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length: (qubit + 1) * segment_length]
            for feature in segment:
                # Apply Rz rotation with angle (π/2) * feature
                qml.RZ(phi=(np.pi / 2) * feature, wires=[qubit])
                # Follow with Ry rotation with angle π * feature
                qml.RY(phi=np.pi * feature, wires=[qubit])

        # ----- Cross Entanglement Layer (U_cross) -----
        # For even number of qubits, connect diametrically opposite qubits using CZ gates.
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                j = i + half
                qml.CZ(wires=[i, j])
        # If the number of qubits is odd, this layer can be skipped or defined differently.
