import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class AlternativePermutationFeatureMap(BaseFeatureMap):
    """
    Alternative Permutation with 0.93π Scaling and Graded Local Entanglement feature map.

    This feature map implements the following design steps:
      1. Input Permutation:
         The 80-dimensional input features are permuted using the rule P(i) = (i+2) mod 80, redistributing
         the high-variance components across the qubit register.

      2. Redundant Encoding:
         Each feature is redundantly encoded on two qubits using the mappings:
            - i mod 10
            - (i+1) mod 10
         This ensures that all classical information is preserved even in the presence of noise.

      3. Variance-Aware Rotations:
         A rotation schedule is applied as follows:
            - Features 1–25 (indices 0 to 24) use fixed RX rotations.
            - Features 26–80 (indices 25 to 79) use a cyclic sequence of rotations (RX, RY, RZ).
         In both cases, the rotation angle is scaled by 0.93·π multiplied by the corresponding permuted feature value.

      4. Graded Local Entanglement:
         Targeted CZ connections are applied on specific qubit pairs T = {(0,5), (1,6), (2,7), (3,8), (4,9)}.
         The activation strength of these links is modulated by a noise calibration factor g, implemented via a
         fractional CZ operation using ControlledPhaseShift with phase g·π.

      5. Global Entanglement:
         A complete graph of CZ gates is applied across all qubits to enforce global quantum correlations.

    Note: Although the design can be generalized, this implementation is executed on a 10-qubit simulator.
          The optional normalization factor N is omitted as it does not impact measurement probabilities.
    """
    def __init__(self, n_qubits: int, rotation_scale: float = 0.93 * np.pi, g: float = 0.5) -> None:
        """
        Initialize the Alternative Permutation feature map.

        Args:
            n_qubits (int): Number of qubits. This design is typically executed on a 10-qubit system.
            rotation_scale (float, optional): Scaling factor for the rotation angles, default is 0.93π.
            g (float, optional): Noise calibration factor for graded local entanglement, default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.g: float = g
        self.n_features: int = 80

        # Define alternative permutation: P(i) = (i+2) mod 80
        self.permutation = np.array([(i + 2) % self.n_features for i in range(self.n_features)])

        # Build mapping from qubit to feature indices (redundant encoding).
        # Each feature i is encoded on qubit (i mod n_qubits) and ((i+1) mod n_qubits).
        self.qubit_features = {q: [] for q in range(self.n_qubits)}
        for i in range(self.n_features):
            qubit1 = i % self.n_qubits
            qubit2 = (i + 1) % self.n_qubits
            self.qubit_features[qubit1].append(i)
            self.qubit_features[qubit2].append(i)

        # Remove duplicates and sort the feature indices for each qubit
        for q in range(self.n_qubits):
            self.qubit_features[q] = sorted(set(self.qubit_features[q]))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Alternative Permutation feature map.

        The circuit performs the following operations:
          1. Redundant Encoding with Variance-Aware Rotations:
             - For each qubit q, iterate over the features mapped to it (via redundant encoding).
             - Permute the feature index using P(i) = (i+2) mod 80.
             - For features 1–25 (indices 0 to 24): apply a fixed RX rotation.
             - For features 26–80 (indices 25 to 79): apply a cyclic rotation sequence (RX, RY, RZ),
               with the rotation angle set to 0.93π multiplied by the input feature value at the permuted index.
          2. Graded Local Entanglement:
             - Apply a fractional CZ operation using ControlledPhaseShift on targeted qubit pairs
               T = {(0,5), (1,6), (2,7), (3,8), (4,9)}, with phase = g·π.
          3. Global Entanglement:
             - Apply CZ gates between every distinct pair of qubits to form a complete entanglement graph.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values in the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1: Redundant Encoding with Variance-Aware Rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Compute the permuted feature index using P(i) = (i+2) mod 80
                permuted_index = self.permutation[feature_index]
                angle = self.rotation_scale * x[permuted_index]

                if feature_index < 25:
                    # For features 1–25: use fixed RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26–80: use a cyclic rotation sequence (RX, RY, RZ)
                    rotation_choice = (feature_index - 25) % 3
                    if rotation_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif rotation_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 2: Graded Local Entanglement
        # Targeted qubit pairs T = {(0,5), (1,6), (2,7), (3,8), (4,9)}
        targeted_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for (q, r) in targeted_pairs:
            qml.ControlledPhaseShift(phi=self.g * np.pi, wires=[q, r])

        # Stage 3: Global Entanglement
        # Apply CZ gates between every distinct pair of qubits (complete graph)
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # Note: A normalization factor N is indicated in the design but is omitted here, as it does not affect
        # the outcomes of quantum measurements.
