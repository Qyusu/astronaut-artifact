import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual Alternating with Optimized Cross Entanglement Feature Map.

    This feature map implements the following sequence of operations on an n_qubit quantum register (typically 10 qubits):

      1. First Encoding Layer (U_first):
         For each qubit (each representing a group of 8 features from the 80-dimensional PCA-reduced input),
         apply a sequence of rotations where for each feature in the group we perform:
             - R_y rotation with angle = π * feature
             - R_z rotation with angle = (π/2) * feature
         This ensures that every feature is uniquely encoded without any averaging.

      2. Ring Entanglement (U_ring):
         A cyclic pattern of entanglement is imposed by applying controlled-Z (CZ) gates between each qubit
         and its immediate neighbor (with wrap-around), thereby capturing local correlations.

      3. Second Encoding Layer (U_second):
         For each qubit, a complementary encoding is performed by applying for each feature in the group:
             - R_z rotation with angle = (π/2) * feature
             - R_y rotation with angle = π * feature
         The reversal of the rotation order provides a different, complementary representation.

      4. Cross Entanglement (U_cross):
         Finally, a cross entanglement layer connects qubits that are diametrically opposed.
         For a 10-qubit system, this is achieved by applying CZ gates between qubits (0,5), (1,6), (2,7), (3,8), and (4,9),
         which enhances global correlations.

    The overall operation on the state |0⟩^(⊗n_qubits) is given by:
      Φ(x) = U_cross [ ⊗_{j=1}^{n_qubits} ∏_{k=1}^{segment_length} R_z((π/2)·x_{segment}) R_y(π·x_{segment}) ]
             U_ring [ ⊗_{j=1}^{n_qubits} ∏_{k=1}^{segment_length} R_y(π·x_{segment}) R_z((π/2)·x_{segment}) ] |0⟩^(⊗n_qubits).

    Note:
      - The input x is an 80-dimensional vector which is divided equally among the qubits.
      - Although the design does not inherently depend on the number of qubits, this implementation
        is intended for execution on a 10-qubit simulator.
    """

    def __init__(self, 
                 n_qubits: int, 
                 scale_first_ry: float = np.pi, 
                 scale_first_rz: float = np.pi/2, 
                 scale_second_ry: float = np.pi, 
                 scale_second_rz: float = np.pi/2) -> None:
        """
        Initialize the Dual Alternating with Optimized Cross Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The input dimension must be divisible by n_qubits.
            scale_first_ry (float, optional): Scaling factor for R_y in the first encoding layer. Defaults to π.
            scale_first_rz (float, optional): Scaling factor for R_z in the first encoding layer. Defaults to π/2.
            scale_second_ry (float, optional): Scaling factor for R_y in the second encoding layer. Defaults to π.
            scale_second_rz (float, optional): Scaling factor for R_z in the second encoding layer. Defaults to π/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scale_first_ry = scale_first_ry
        self.scale_first_rz = scale_first_rz
        self.scale_second_ry = scale_second_ry
        self.scale_second_rz = scale_second_rz

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dual Alternating with Optimized Cross Entanglement feature map.

        The 80-dimensional input vector x is divided into n_qubits equal segments. For each qubit:
          1. First Encoding Layer: Apply, for every feature in the segment, an R_y rotation followed by an R_z rotation.
          2. Ring Entanglement: Apply a CZ gate between each qubit and its immediate neighbor (cyclically).
          3. Second Encoding Layer: Apply, for every feature in the segment, an R_z rotation followed by an R_y rotation.
          4. Cross Entanglement: Apply CZ gates between diametrically opposed qubits (e.g., qubit 0 with qubit 5, etc.).

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # --- First Encoding Layer ---
        # For each qubit, apply R_y then R_z for all features in its segment
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.scale_first_ry * feature, wires=[qubit])
                qml.RZ(phi=self.scale_first_rz * feature, wires=[qubit])

        # --- Ring Entanglement Layer (U_ring) ---
        # Apply CZ gates in a cyclic pattern to entangle each qubit with its immediate neighbor
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Layer ---
        # For each qubit, apply R_z then R_y for all features in its segment (reversed order)
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.scale_second_rz * feature, wires=[qubit])
                qml.RY(phi=self.scale_second_ry * feature, wires=[qubit])

        # --- Cross Entanglement Layer (U_cross) ---
        # Connect diametrically opposed qubits. For a 10-qubit system, connect qubits (0,5), (1,6), (2,7), (3,8), (4,9).
        for qubit in range(self.n_qubits // 2):
            qml.CZ(wires=[qubit, qubit + self.n_qubits // 2])
