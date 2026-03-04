import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Scaling Dual Alternation – Amplified Second Feature Map.

    This feature map divides an 80-dimensional input (PCA-reduced MNIST) into 10 segments of 8 features each,
    with each segment corresponding to a qubit. The circuit executes the following steps:

    1. First Encoding Layer:
       For each qubit, for each of its 8 features, apply an RY rotation followed by an RZ rotation using
       angles scaled by 3π/4. This provides a balanced yet moderate phase encoding.

    2. Ring Entanglement Layer (U_ring):
       Apply controlled-Z (CZ) gates between adjacent qubits in a ring topology to capture local correlations.

    3. Second Encoding Layer:
       For each qubit, for every feature, apply rotations in reversed order: first RZ then RY.
       Here the rotation angles are amplified by a scaling factor π to accentuate global differences.

    4. Cross Entanglement Layer (U_cross):
       Connect diametrically opposed qubits (i.e., qubit j with qubit (j + n/2) modulo n) via CZ gates,
       reinforcing global correlations.

    Note:
      - The input vector x is assumed to have a length divisible by the number of qubits (e.g., 80 for 10 qubits).
      - A pre-normalization of x (e.g., mapping to [-1, 1]) is advised externally to avoid phase wrapping on NISQ devices.
      - All parameters used here are fixed and non-trainable to maintain stability and interpretability.
    """

    def __init__(self, n_qubits: int, first_scale: float = (3 * np.pi) / 4, second_scale: float = np.pi) -> None:
        """Initialize the Hybrid Scaling Dual Alternation – Amplified Second feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            first_scale (float, optional): Scaling factor for the first encoding layer rotations (RY then RZ).
                                           Defaults to 3π/4.
            second_scale (float, optional): Scaling factor for the second encoding layer rotations (RZ then RY).
                                            Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.first_scale = first_scale
        self.second_scale = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Hybrid Scaling Dual Alternation – Amplified Second feature map.
        The circuit applies the following layers sequentially:
          1. First Encoding Layer:
             For each qubit, apply an RY rotation followed by an RZ rotation with angles computed as (3π/4) * x_feature.
          2. Ring Entanglement Layer:
             Apply CZ gates between neighboring qubits in a cyclic ring topology.
          3. Second Encoding Layer:
             For each qubit, apply an RZ rotation followed by an RY rotation with angles computed as π * x_feature.
          4. Cross Entanglement Layer:
             Apply CZ gates between diametrically opposed qubits (i.e., qubit j with qubit (j + n/2)).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # --- First Encoding Layer: Apply RY then RZ with scaling factor 3π/4 ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length : (qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.first_scale * feature, wires=[qubit])
                qml.RZ(phi=self.first_scale * feature, wires=[qubit])

        # --- Ring Entanglement Layer: Apply CZ gates in a ring topology ---
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Layer: Apply RZ then RY with scaling factor π ---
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
