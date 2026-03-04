import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Calibrated Hybrid Scaling with Pre-Normalization Feature Map.

    In this feature map, the 80-dimensional input (obtained via PCA) is first re-normalized using the
    transformation T(x) = 2x - 1, mapping the data from [0, 1] to [-1, 1]. The input is then divided into
    10 segments of 8 features each, with each segment assigned to a dedicated qubit.

    The circuit consists of the following layers:
      1. First Encoding Layer:
         For each qubit, sequentially apply an RY rotation followed by an RZ rotation with angles computed as
         π · T(x), providing a strong phase encoding.

      2. Ring Entanglement Layer:
         Introduce local quantum correlations by applying controlled-Z (CZ) gates between adjacent qubits in a
         cyclic ring topology.

      3. Second Encoding Layer:
         For each qubit, sequentially apply an RZ rotation followed by an RY rotation with angles computed as
         (3π/4) · T(x), generating a complementary phase signature with moderated amplification.

      4. Cross Entanglement Layer:
         Reinforce global correlations by connecting diametrically opposed qubits using CZ gates.

    Offline calibration ensures that the fixed scaling factors and pre-normalization procedure are
    optimally set to mitigate phase wrapping and enhance constructive quantum interference.
    """

    def __init__(self, n_qubits: int, first_scale: float = np.pi, second_scale: float = (3 * np.pi) / 4) -> None:
        """Initialize the Calibrated Hybrid Scaling with Pre-Normalization feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            first_scale (float, optional): Scaling factor for the first encoding layer (RY then RZ rotations). Defaults to π.
            second_scale (float, optional): Scaling factor for the second encoding layer (RZ then RY rotations). Defaults to 3π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.first_scale = first_scale
        self.second_scale = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Calibrated Hybrid Scaling with Pre-Normalization feature map.

        The circuit applies the following steps sequentially:
          1. Pre-Normalization: Transform the input features using T(x) = 2x - 1, mapping [0, 1] to [-1, 1].
          2. First Encoding Layer: For each qubit, apply an RY rotation followed by an RZ rotation with angles
             given by π · (2x - 1).
          3. Ring Entanglement Layer: Apply CZ gates between adjacent qubits in a cyclic ring topology.
          4. Second Encoding Layer: For each qubit, apply an RZ rotation followed by an RY rotation with angles
             given by (3π/4) · (2x - 1).
          5. Cross Entanglement Layer: Connect diametrically opposed qubits using CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Pre-normalization: Map x from [0, 1] to [-1, 1]
        x_normalized = 2 * x - 1
        total_features = len(x_normalized)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # --- First Encoding Layer: Apply RY then RZ rotations with scaling factor π ---
        for qubit in range(self.n_qubits):
            segment = x_normalized[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.first_scale * feature, wires=[qubit])
                qml.RZ(phi=self.first_scale * feature, wires=[qubit])

        # --- Ring Entanglement Layer: Connect adjacent qubits in a ring using CZ gates ---
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Layer: Apply RZ then RY rotations with scaling factor 3π/4 ---
        for qubit in range(self.n_qubits):
            segment = x_normalized[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.second_scale * feature, wires=[qubit])
                qml.RY(phi=self.second_scale * feature, wires=[qubit])

        # --- Cross Entanglement Layer: Connect diametrically opposed qubits using CZ gates ---
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
