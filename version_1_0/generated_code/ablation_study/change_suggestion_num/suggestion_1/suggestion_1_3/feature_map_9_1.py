import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Group-Specific Scaling Dual Alternation Map Feature Map.

    This feature map partitions the input vector into groups (segments) and applies group-specific scaling factors
    to each segment. In this design the input vector (of length 80 for example) is divided into 10 segments of 8 features
    (assuming a 10-qubit system). Each segment j has an associated fixed scaling constant c_j which may be derived
    from robust offline statistics (e.g. variance, interquartile range or median absolute deviation).

    The circuit is built as follows:
      1. First Encoding Stage:
         For each qubit (group j), the corresponding 8 features are encoded using an R_y rotation followed by an R_z
         rotation. The rotation angles are computed as c_j * π * x, where x is the feature value.

      2. Ring Entanglement Layer:
         Controlled-Z (CZ) gates are applied between adjacent qubits in a cyclic (ring) topology to capture local
         inter-group correlations.

      3. Second Encoding Stage:
         For each qubit, the encoding is mirrored by applying R_z then R_y rotations using a reduced scaling factor.
         The rotation angles are given by c_j * (3π/4) * x for each feature in the group.

      4. Cross Entanglement Layer:
         Finally, CZ gates are applied between diametrically opposed qubits to enforce strong global correlations.

    Note:
      - The input x is assumed to be a normalized vector with values in [0, 1].
      - The number of features (length of x) must be divisible by n_qubits.
      - The cross entanglement layer requires an even number of qubits.
    """

    def __init__(self, n_qubits: int, first_scale: float = np.pi, second_scale: float = 3 * np.pi / 4, scaling_factors: np.ndarray = None) -> None:
        """Initialize the Group-Specific Scaling Dual Alternation Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this would typically be set to 10.
            first_scale (float, optional): Scaling factor for the first encoding stage (multiplied by π). Defaults to π.
            second_scale (float, optional): Scaling factor for the second encoding stage (multiplied by 3π/4). Defaults to 3π/4.
            scaling_factors (np.ndarray, optional): Array of fixed scaling constants c_j for each qubit.
                                                     If None, an array of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.first_scale: float = first_scale
        self.second_scale: float = second_scale

        if scaling_factors is None:
            # Default scaling factors: c_j = 1 for all qubits
            self.scaling_factors = np.ones(n_qubits)
        else:
            if len(scaling_factors) != n_qubits:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must match n_qubits ({n_qubits}).")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Group-Specific Scaling Dual Alternation Map.

        The circuit consists of the following stages:
          1. First Encoding Stage:
             - For each qubit (group j), the relevant segment of input features is encoded via an R_y rotation
               followed by an R_z rotation with angles: c_j · π · x.
          2. Ring Entanglement Layer:
             - Controlled-Z (CZ) gates are applied between adjacent qubits in a ring configuration.
          3. Second Encoding Stage:
             - For each qubit, the input features are encoded again, but in the reversed order (R_z then R_y) with
               angles: c_j · (3π/4) · x.
          4. Cross Entanglement Layer:
             - CZ gates are applied between diametrically opposed qubits to enforce global correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values in the range [0, 1].
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by the number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # --- First Encoding Stage ---
        # For each qubit, encode its segment of features using R_y then R_z rotations
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            c_j: float = self.scaling_factors[qubit]
            for feature in segment:
                angle: float = c_j * self.first_scale * feature
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

        # --- Ring Entanglement Layer ---
        # Apply CZ gates between adjacent qubits in a cyclic ring
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Stage ---
        # For each qubit, encode its segment again using R_z then R_y rotations with a reduced scaling factor
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            c_j: float = self.scaling_factors[qubit]
            for feature in segment:
                angle: float = c_j * self.second_scale * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # --- Cross Entanglement Layer ---
        # Connect diametrically opposed qubits via CZ gates to enforce global correlations
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half: int = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
