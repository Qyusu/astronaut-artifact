import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class AlternativePermutationTargetedPairEntanglementFeatureMap(BaseFeatureMap):
    """
    Alternative Permutation with 0.91π Scaling and Targeted Pair Entanglement feature map.

    This feature map performs the following steps:
      1. Permutation: The 80-dimensional input is permuted using P(i) = (i + 5) mod 80 to uniformly shuffle
         and disperse high-variance features across the qubit register.
      2. Redundant Encoding: Each of the 80 features is encoded onto two qubits using the mappings
         (i mod 10) and ((i + 1) mod 10), ensuring complete representation of the input data.
      3. Variance-Aware Rotations:
         - For feature indices 0 to 24 (corresponding to features 1–25), a fixed RX rotation is applied.
         - For feature indices 25 to 79 (corresponding to features 26–80), a cyclic sequence of RX, RY, and RZ rotations
           is applied. In both cases, rotation angles are scaled by 0.91·π multiplied by the feature value
           (after permutation).
      4. Targeted Local Entanglement:
         - Specific qubit pairs are entangled to capture strong localized correlations due to redundant encoding.
           The targeted pairs are: (0,5), (1,6), (2,7), (3,8), and (4,9).
      5. Global Entanglement:
         - A complete graph of CZ gates is applied across all qubits to integrate high-order, long-range interactions.

    The circuit is constructed to run on a 10-qubit simulator, while the design is independent of the qubit count.
    No measurement operations are included in the circuit.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.91 * np.pi) -> None:
        """
        Initialize the Alternative Permutation with Targeted Pair Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. This design is optimized for a 10-qubit system.
            rotation_scale (float, optional): Scaling factor for rotation angles. Default is 0.91·π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Define the alternative permutation: P(i) = (i + 5) mod 80
        self.permutation = np.array([(i + 5) % self.n_features for i in range(self.n_features)])

        # Map each qubit to the list of feature indices that will be encoded onto it via redundant encoding.
        # Each feature i is encoded on qubit (i mod n_qubits) and qubit ((i+1) mod n_qubits).
        self.qubit_features = {}
        for q in range(self.n_qubits):
            features_for_q = []
            for i in range(self.n_features):
                if (i % self.n_qubits == q) or (((i + 1) % self.n_qubits) == q):
                    features_for_q.append(i)
            features_for_q.sort()
            self.qubit_features[q] = features_for_q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Alternative Permutation with Targeted Pair Entanglement feature map.

        The circuit performs the following operations:
          1. Redundant encoding with variance-aware rotations:
             - The input x is first permuted using P(i) = (i + 5) mod 80.
             - For each qubit q, for every feature index i that maps to q (i mod 10 == q or (i+1) mod 10 == q),
               the rotation angle is computed as 0.91·π·x[P(i)].
             - If i < 25 (features 1–25), an RX rotation is applied; for i ≥ 25 (features 26–80), rotations
               are applied in a cyclic pattern of RX, RY, and RZ.
          2. Targeted Local Entanglement:
             - CZ gates are applied to the specific qubit pairs: (0,5), (1,6), (2,7), (3,8), and (4,9).
          3. Global Entanglement:
             - A complete graph of CZ gates is applied between every pair of distinct qubits.

        Args:
            x (np.ndarray): 80-dimensional input vector with values in the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1: Redundant encoding with variance-aware rotations using permuted features
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Apply the alternative permutation: use permuted feature index
                permuted_index = self.permutation[feature_index]
                angle = self.rotation_scale * x[permuted_index]

                if feature_index < 25:
                    # For features 1–25 (indices 0 to 24): use RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26–80: apply rotations in a cyclic pattern among RX, RY, and RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 2: Targeted Local Entanglement
        # Connect specific qubit pairs: (0,5), (1,6), (2,7), (3,8), and (4,9)
        targeted_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for pair in targeted_pairs:
            qml.CZ(wires=[pair[0], pair[1]])

        # Stage 3: Global Entanglement
        # Apply CZ gates between every distinct pair of qubits for complete graph connectivity
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # The quantum circuit is now fully constructed with redundant rotation encoding,
        # targeted local entanglement, and a complete graph of global entanglement.