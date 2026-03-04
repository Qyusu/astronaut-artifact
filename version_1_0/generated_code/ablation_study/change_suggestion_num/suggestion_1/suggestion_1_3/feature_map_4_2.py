import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Harmonized Triple Alternating with Star Entanglement Feature Map.

    This feature map maps 80-dimensional PCA-reduced MNIST data onto a quantum circuit with n_qubits qubits
    (typically 10). The 80 features are divided into n_qubits groups, each of equal size, and are encoded
    on individual qubits using non-trainable, linear rotations. The circuit consists of the following layers:

      1. First Encoding Layer:
         For each qubit, for every feature in its assigned segment, apply:
           - R_y rotation with angle = π * feature
           - R_z rotation with angle = (π/2) * feature

      2. Ring Entanglement Layer (U_ring):
         Apply controlled-Z (CZ) gates between each qubit and its immediate neighbor (with cyclic wrap-around),
         capturing local interactions.

      3. Second Encoding Layer:
         For each qubit, for every feature in its segment, apply the rotations in reversed order:
           - R_z rotation with angle = (π/2) * feature
           - R_y rotation with angle = π * feature

      4. Third Encoding Layer:
         For each qubit, repeat the first encoding layer (R_y then R_z) to reinforce the encoding patterns.

      5. Star Entanglement Layer (U_star):
         Designate qubit 0 as the hub and apply CZ gates between this hub and all other qubits,
         thereby aggregating global correlations.

    The overall operation applied to the initial state |0⟩^(⊗n_qubits) follows the formula:

      Φ(x) = U_star [ ⊗_{j=1}^{n_qubits} ∏_{k=1}^{segment_length} R_y(π·x_{segment}) R_z((π/2)·x_{segment}) ]
             U_third [ ⊗_{j=1}^{n_qubits} ∏_{k=1}^{segment_length} R_z((π/2)·x_{segment}) R_y(π·x_{segment}) ]
             U_ring  [ ⊗_{j=1}^{n_qubits} ∏_{k=1}^{segment_length} R_y(π·x_{segment}) R_z((π/2)·x_{segment}) ] |0⟩^(⊗n_qubits).

    Note:
      - The input vector x should have a length that is divisible by n_qubits. For 80 features and 10 qubits,
        each qubit encodes 8 features.
    """

    def __init__(self, n_qubits: int, scale_ry: float = np.pi, scale_rz: float = np.pi/2) -> None:
        """Initialize the Harmonized Triple Alternating with Star Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The input dimension must be divisible by n_qubits.
            scale_ry (float, optional): Scaling factor for R_y rotations. Defaults to π.
            scale_rz (float, optional): Scaling factor for R_z rotations. Defaults to π/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scale_ry = scale_ry
        self.scale_rz = scale_rz

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Harmonized Triple Alternating with Star Entanglement feature map.

        The 80-dimensional input vector x is divided into n_qubits equal segments. For each qubit:
          1. First Encoding Layer: Apply R_y (π * x) followed by R_z ((π/2) * x) for each feature in the segment.
          2. Ring Entanglement Layer: Apply CZ gates between neighboring qubits in a cyclic pattern.
          3. Second Encoding Layer: Apply R_z ((π/2) * x) followed by R_y (π * x) for each feature in the segment.
          4. Third Encoding Layer: Repeat the first encoding layer (R_y then R_z) for each feature.
          5. Star Entanglement Layer: Designate qubit 0 as the hub and apply CZ gates between it and every other qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # --- First Encoding Layer: R_y then R_z for each feature in the segment ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.scale_ry * feature, wires=[qubit])
                qml.RZ(phi=self.scale_rz * feature, wires=[qubit])

        # --- Ring Entanglement Layer: CZ between each qubit and its neighbor (cyclic) ---
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Layer: R_z then R_y for each feature in the segment ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.scale_rz * feature, wires=[qubit])
                qml.RY(phi=self.scale_ry * feature, wires=[qubit])

        # --- Third Encoding Layer: Repeat first encoding (R_y then R_z) for reinforcement ---
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.scale_ry * feature, wires=[qubit])
                qml.RZ(phi=self.scale_rz * feature, wires=[qubit])

        # --- Star Entanglement Layer: Hub (qubit 0) entangled with all other qubits ---
        hub = 0
        for qubit in range(1, self.n_qubits):
            qml.CZ(wires=[hub, qubit])
