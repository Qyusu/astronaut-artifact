import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Adaptive Uniform Scaling Dual Alternation Map Feature Map.

    This feature map partitions the normalized 80-dimensional input into 10 segments (one per qubit),
    with each segment comprising 8 features. In the first encoding layer, each qubit undergoes an RY rotation
    followed by an RZ rotation with angles given by 1.05π · x, where x is the feature value.
    A ring entanglement layer using Controlled-Z (CZ) gates connects adjacent qubits in a cyclic manner,
    capturing local correlations.

    In the second encoding layer, the encoding order is reversed (RZ then RY) with rotation angles scaled by
    0.70π · x, providing a tempered phase representation. A final cross entanglement layer connects diametrically
    opposed qubits, ensuring robust global correlations and enhanced kernel expressiveness.

    Note:
        - The input vector x is expected to have 80 values (or, more generally, a multiple of n_qubits).
        - For the cross entanglement layer, an even number of qubits is required.
    """

    def __init__(self, n_qubits: int, first_scale: float = 1.05 * np.pi, second_scale: float = 0.70 * np.pi) -> None:
        """Initialize the Adaptive Uniform Scaling Dual Alternation Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10.
            first_scale (float, optional): Scaling factor for the first encoding stage (applied as 1.05π). Defaults to 1.05π.
            second_scale (float, optional): Scaling factor for the second encoding stage (applied as 0.70π). Defaults to 0.70π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.first_scale: float = first_scale
        self.second_scale: float = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Uniform Scaling Dual Alternation Map.
        
        The circuit consists of the following stages:
          1. First Encoding Stage:
             Apply RY followed by RZ rotations on each qubit with angles scaled by 1.05π·x.
          2. Ring Entanglement Layer:
             Apply Controlled-Z (CZ) gates between adjacent qubits in a cyclic (ring) configuration.
          3. Second Encoding Stage:
             Apply RZ followed by RY rotations with angles scaled by 0.70π·x.
          4. Cross Entanglement Layer:
             Apply CZ gates between diametrically opposite qubits to enforce global correlations.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values in the range [0, 1].
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by the number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # --- First Encoding Stage ---
        # For each qubit, encode the corresponding segment via RY followed by RZ rotations scaled by 1.05π
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                angle: float = self.first_scale * feature
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

        # --- Ring Entanglement Layer ---
        # Apply CZ gates between adjacent qubits in a cyclic ring topology
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Stage ---
        # For each qubit, re-encode using RZ followed by RY rotations scaled by 0.70π
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                angle: float = self.second_scale * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # --- Cross Entanglement Layer ---
        # Ensure an even number of qubits for diametrically opposed connections
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half: int = self.n_qubits // 2
        for qubit in range(half):
            qml.CZ(wires=[qubit, qubit + half])
