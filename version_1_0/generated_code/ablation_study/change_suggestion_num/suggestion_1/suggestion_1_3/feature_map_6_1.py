import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Scaling Dual Alternation – Amplified First Feature Map.

    This feature map divides an 80-dimensional PCA-reduced MNIST input into 10 segments of 8 features each,
    with each segment corresponding to a qubit. The circuit proceeds as follows:

    1. First Encoding Layer:
       For each qubit, iterate over its 8 features and apply an RY rotation followed by an RZ rotation using angles
       computed as π * feature. This amplified rotation enhances phase sensitivity.

    2. Ring Entanglement Layer (U_ring):
       Connect adjacent qubits in a cyclic (ring) topology using Controlled-Z (CZ) gates to capture local correlations.

    3. Second Encoding Layer:
       For each qubit, iterate over its features and apply rotations in reverse order: first an RZ and then an RY rotation.
       Here, the rotation angles are scaled by 3π/4 to introduce a complementary phase profile.

    4. Cross Entanglement Layer (U_cross):
       Establish global correlations by connecting qubits that are diametrically opposed (i.e., qubit j with qubit (j + n/2)).

    Note:
      - It is assumed that the input vector x has a length divisible by the number of qubits (e.g., 80 for 10 qubits).
      - Optionally, a linear pre-normalization might be applied to x (e.g., mapping to [-1, 1]) externally before
        encoding, to prevent phase wrapping and ensure operational optimality on NISQ devices.

    The overall circuit implements:
      |0⟩^(⊗n) → [First Encoding] → [Ring Entanglement] → [Second Encoding] → [Cross Entanglement]
    """

    def __init__(self, n_qubits: int, first_scale: float = np.pi, second_scale: float = (3 * np.pi) / 4) -> None:
        """Initialize the Hybrid Scaling Dual Alternation – Amplified First feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            first_scale (float, optional): Scaling factor for the first encoding rotations (RY and RZ).
                                            Defaults to π.
            second_scale (float, optional): Scaling factor for the second encoding rotations (RZ and RY).
                                             Defaults to 3π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.first_scale = first_scale
        self.second_scale = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Hybrid Scaling Dual Alternation – Amplified First feature map.

        The circuit applies the following layers in sequence:
          1. First Encoding Layer: For each qubit, apply RY then RZ rotations with angles π * x_feature.
          2. Ring Entanglement Layer: Connect adjacent qubits using CZ gates in a cyclic (ring) topology.
          3. Second Encoding Layer: For each qubit, apply RZ then RY rotations with angles (3π/4) * x_feature.
          4. Cross Entanglement Layer: Connect diametrically opposed qubits to incorporate global correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # --- First Encoding Layer: Apply RY then RZ rotations scaled by π ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length : (qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.first_scale * feature, wires=[qubit])
                qml.RZ(phi=self.first_scale * feature, wires=[qubit])

        # --- Ring Entanglement Layer: Connect each qubit with its neighbor in a cyclic manner ---
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Layer: Apply RZ then RY rotations scaled by 3π/4 ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length : (qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.second_scale * feature, wires=[qubit])
                qml.RY(phi=self.second_scale * feature, wires=[qubit])

        # --- Cross Entanglement Layer: Connect diametrically opposed qubits ---
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
