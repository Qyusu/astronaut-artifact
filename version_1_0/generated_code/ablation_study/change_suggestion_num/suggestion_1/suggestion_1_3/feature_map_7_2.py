import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Adaptive Calibration with Blended Scaling Factors Feature Map.
    
    This feature map implements the following steps:
      1. Calibration: Applies a linear transformation T(x) = 2x - 1 to map input features from [0, 1] to [-1, 1].
      2. Feature Partitioning: Divides the 80-dimensional input into n_qubits segments (e.g., 10 segments for a 10-qubit system).
      3. First Encoding Stage: For each qubit, applies an RY rotation followed by an RZ rotation with rotation angles computed as 0.9π * T(x).
      4. Ring Entanglement Layer: Introduces local correlations by applying controlled-Z (CZ) gates between adjacent qubits in a ring topology.
      5. Second Encoding Stage: For each qubit, applies an RZ rotation followed by an RY rotation with rotation angles computed as 0.8π * T(x).
      6. Cross Entanglement Layer: Couples diametrically opposed qubits using CZ gates to enforce global correlations.
      
    The fixed scaling factors (0.9π and 0.8π) serve as an implicit form of regularization by controlling the Lipschitz constant of the feature map.
    """

    def __init__(self, n_qubits: int, first_scale: float = 0.9 * np.pi, second_scale: float = 0.8 * np.pi) -> None:
        """Initialize the Adaptive Calibration with Blended Scaling Factors feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should ideally be 10.
            first_scale (float, optional): Scaling factor for the first encoding stage (RY then RZ rotations). Defaults to 0.9π.
            second_scale (float, optional): Scaling factor for the second encoding stage (RZ then RY rotations). Defaults to 0.8π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.first_scale = first_scale
        self.second_scale = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Calibration with Blended Scaling Factors feature map.
        
        The circuit performs the following operations:
          1. Pre-calibration: Transform input features using T(x) = 2x - 1.
          2. First Encoding Stage: For each qubit, apply an RY rotation followed by an RZ rotation with angles 0.9π * T(x).
          3. Ring Entanglement Layer: Connect adjacent qubits in a cyclic ring using CZ gates.
          4. Second Encoding Stage: For each qubit, apply an RZ rotation followed by an RY rotation with angles 0.8π * T(x).
          5. Cross Entanglement Layer: Couple diametrically opposed qubits via CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Calibration: Map input from [0, 1] to [-1, 1]
        x_calibrated = 2 * x - 1

        total_features = len(x_calibrated)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by the number of qubits {self.n_qubits}.")

        segment_length = total_features // self.n_qubits

        # --- First Encoding Stage: Apply RY then RZ rotations with scaling factor 0.9π ---
        for qubit in range(self.n_qubits):
            segment = x_calibrated[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.first_scale * feature, wires=[qubit])
                qml.RZ(phi=self.first_scale * feature, wires=[qubit])

        # --- Ring Entanglement Layer: Connect adjacent qubits in a cyclic ring using CZ gates ---
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Stage: Apply RZ then RY rotations with scaling factor 0.8π ---
        for qubit in range(self.n_qubits):
            segment = x_calibrated[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.second_scale * feature, wires=[qubit])
                qml.RY(phi=self.second_scale * feature, wires=[qubit])

        # --- Cross Entanglement Layer: Couple diametrically opposed qubits using CZ gates ---
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
