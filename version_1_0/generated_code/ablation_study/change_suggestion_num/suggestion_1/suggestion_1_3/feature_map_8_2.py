import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Calibrated Amplified Dual Alternation Revisited Feature Map.

    This feature map implements the following operations:
      1. Offline Calibration: The PCA-reduced input (normalized in [0,1]) is recalibrated using T(x)=2x-1, mapping it to [-1,1].
      2. Group-Specific Scaling: Each of the 10 feature segments (assumed to be equal partitions of the input) can have an associated fixed scaling factor S_j that adjusts rotation amplitude. 
      3. First Encoding Layer: For each qubit (each segment), process its 8 features by applying an RY rotation followed by an RZ rotation. Each rotation uses an angle computed as π * S_j * (2x-1), ensuring robust phase accumulation.
      4. Ring Entanglement Layer: Apply controlled-Z (CZ) gates between adjacent qubits in a cyclic ring to capture local correlations.
      5. Second Encoding Layer: For each qubit, process its 8 features by applying an RZ rotation followed by an RY rotation using a reduced scaling factor, computed as (3π/4) * S_j * (2x-1), to fine-tune the interference pattern.
      6. Cross Entanglement Layer: Connect diametrically opposed qubits via CZ gates to enforce strong global correlations.

    Note: The feature map does not depend on the number of qubits, but the design assumes an 80-dimensional input partitioned into 10 segments. When executed on a 10-qubit simulator, each qubit encodes 8 features.
    """
    def __init__(self, n_qubits: int, first_scale: float = np.pi, second_scale: float = 3 * np.pi / 4, scaling_factors: np.ndarray = None) -> None:
        """Initialize the Calibrated Amplified Dual Alternation Revisited feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should ideally be 10.
            first_scale (float, optional): Scaling factor for the first encoding layer rotations. Defaults to π.
            second_scale (float, optional): Scaling factor for the second encoding layer rotations. Defaults to 3π/4.
            scaling_factors (np.ndarray, optional): Array of group-specific scaling factors S_j for each of the n_qubits segments. If None, an array of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.first_scale = first_scale
        self.second_scale = second_scale
        if scaling_factors is None:
            # Default: no additional scaling, i.e. S_j = 1 for all qubits
            self.scaling_factors = np.ones(n_qubits)
        else:
            if len(scaling_factors) != n_qubits:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must match n_qubits ({n_qubits}).")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Calibrated Amplified Dual Alternation Revisited feature map.

        The circuit consists of the following stages:
          1. Offline Calibration: Recalibrate input features with T(x)=2x-1.
          2. First Encoding Layer: For each qubit, apply an RY rotation followed by an RZ rotation with angles π * S_j * (2x-1).
          3. Ring Entanglement Layer: Apply controlled-Z gates between adjacent qubits (cyclic).
          4. Second Encoding Layer: For each qubit, apply an RZ rotation followed by an RY rotation with angles (3π/4) * S_j * (2x-1).
          5. Cross Entanglement Layer: Connect diametrically opposed qubits via controlled-Z gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values in the range [0,1].
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by the number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # Offline calibration: Map x from [0,1] to [-1,1]
        calibrated_x = 2 * x - 1

        # --- First Encoding Stage ---
        # For each qubit, process its segment of features with RY then RZ rotations using the first scaling factor
        for qubit in range(self.n_qubits):
            # Extract the corresponding segment of features
            segment = calibrated_x[qubit * segment_length:(qubit + 1) * segment_length]
            s_j = self.scaling_factors[qubit]
            for feature in segment:
                angle = self.first_scale * s_j * feature
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

        # --- Ring Entanglement Layer ---
        # Apply controlled-Z gates between each qubit and its adjacent neighbor in a cyclic ring
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Stage ---
        # For each qubit, process its segment of features with RZ then RY rotations using the second scaling factor
        for qubit in range(self.n_qubits):
            segment = calibrated_x[qubit * segment_length:(qubit + 1) * segment_length]
            s_j = self.scaling_factors[qubit]
            for feature in segment:
                angle = self.second_scale * s_j * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # --- Cross Entanglement Layer ---
        # Connect diametrically opposed qubits to enforce global correlations
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
