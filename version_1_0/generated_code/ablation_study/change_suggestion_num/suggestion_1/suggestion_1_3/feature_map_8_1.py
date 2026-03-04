import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Reverted Calibration with Amplified Scaling Feature Map.

    This feature map implements the following operations:
      1. Feature Partitioning: The 80-dimensional input is partitioned into n_qubits segments (e.g., 10 segments for a 10-qubit system), with 8 features per segment.
      2. First Encoding Stage: For each qubit, sequentially apply an RY rotation followed by an RZ rotation, with each rotation angle computed as π·x, where x is the corresponding input feature. This provides strong phase accumulation without additional calibration.
      3. Ring Entanglement Layer: Introduce local correlations by connecting adjacent qubits in a cyclic ring via controlled-Z (CZ) gates.
      4. Second Encoding Stage: For each qubit, apply an RZ rotation followed by an RY rotation with each rotation angle computed as (3π/4)·x, reversing the order to temper the phase accumulation and produce a complementary phase profile.
      5. Cross Entanglement Layer: Connect diametrically opposed qubits with CZ gates to capture global correlations.

    Note: This feature map assumes the input is already normalized in the range [0,1] and does not apply any additional calibration mapping.
    """

    def __init__(self, n_qubits: int, first_scale: float = np.pi, second_scale: float = 3 * np.pi / 4) -> None:
        """Initialize the Reverted Calibration with Amplified Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should ideally be 10.
            first_scale (float, optional): Scaling factor for the first encoding stage rotations (RY then RZ). Defaults to π.
            second_scale (float, optional): Scaling factor for the second encoding stage rotations (RZ then RY). Defaults to 3π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.first_scale = first_scale
        self.second_scale = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Reverted Calibration with Amplified Scaling feature map.

        The circuit consists of the following stages:
          1. First Encoding Stage: For each qubit, apply an RY rotation followed by an RZ rotation with angles computed as π * x.
          2. Ring Entanglement Layer: Apply CZ gates between each qubit and its adjacent neighbor in a cyclic ring to embed local correlations.
          3. Second Encoding Stage: For each qubit, apply an RZ rotation followed by an RY rotation with angles computed as (3π/4) * x.
          4. Cross Entanglement Layer: Connect diametrically opposed qubits via CZ gates to capture global correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values in the range [0,1].
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by the number of qubits {self.n_qubits}.")

        segment_length = total_features // self.n_qubits

        # --- First Encoding Stage: Apply RY then RZ rotations with scaling factor π ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.first_scale * feature, wires=[qubit])
                qml.RZ(phi=self.first_scale * feature, wires=[qubit])

        # --- Ring Entanglement Layer: Connect adjacent qubits in a cyclic ring using CZ gates ---
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Stage: Apply RZ then RY rotations with scaling factor 3π/4 ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.second_scale * feature, wires=[qubit])
                qml.RY(phi=self.second_scale * feature, wires=[qubit])

        # --- Cross Entanglement Layer: Connect diametrically opposed qubits using CZ gates ---
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
