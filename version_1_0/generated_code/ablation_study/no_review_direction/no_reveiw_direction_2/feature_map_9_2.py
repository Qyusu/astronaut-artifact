import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class OptimizedPermutationFeatureMap(BaseFeatureMap):
    """
    Optimized Permutation with Alternative 0.92π Scaling and Targeted Pairwise Entanglement feature map.

    This feature map implements the following steps:
      1. Permutation of Input Features:
         The 80-dimensional input vector x is rearranged using the permutation P(i) = (i + 4) mod 80. 
         This redistributes high-variance signals across the qubit register.

      2. Redundant Encoding:
         Each feature is encoded onto two qubits using the mappings (i mod 10) and ((i+1) mod 10).
         This ensures that the full 80-dimensional information is preserved.

      3. Variance-Aware Rotations:
         - For the top 25 features (indices 0 to 24), a fixed RX rotation is applied.
         - For features 26 to 80 (indices 25 to 79), a cyclic sequence of rotations (RX, RY, RZ) is used.
           The rotation angles are scaled by 0.92·π multiplied by the feature value.

      4. Local Entanglement:
         Targeted pairwise entanglement is introduced by applying CZ gates on qubit pairs: (0,5), (1,6), (2,7), (3,8), and (4,9).

      5. Global Entanglement:
         A global entanglement layer is applied by implementing a complete graph of CZ gates over all qubits.

    Note: An optional normalization factor (N) is indicated in the design but is omitted here since it does not affect measurement outcomes.
    Although the design is independent of the number of qubits, this implementation is intended for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.92 * np.pi) -> None:
        """
        Initialize the Optimized Permutation feature map.

        Args:
            n_qubits (int): Number of qubits. This design is primarily intended for a 10-qubit system.
            rotation_scale (float, optional): Scaling factor for the rotation angles. Default is 0.92·π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Define the alternative permutation: P(i) = (i + 4) mod 80
        self.permutation = np.array([(i + 4) % self.n_features for i in range(self.n_features)])

        # Build a mapping from qubits to the list of feature indices redundantly encoded on them.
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
        Construct the quantum circuit for the Optimized Permutation feature map.

        The circuit performs the following operations:
          1. Redundant Encoding with Variance-Aware Rotations:
             - Applies a cyclic permutation on the input features via P(i) = (i + 4) mod 80.
             - For each qubit, for every feature index mapped to that qubit, a rotation is applied with angle = 0.92·π·x[P(i)].
             - Fixed RX rotations are applied for feature indices 0 to 24, while indices 25 to 79 use a cyclic pattern of RX, RY, and RZ rotations.

          2. Local Entanglement:
             - CZ gates are applied to the targeted qubit pairs: (0,5), (1,6), (2,7), (3,8), (4,9).

          3. Global Entanglement:
             - A complete graph of CZ gates (i.e. CZ between every distinct pair of qubits) is applied.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values in the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1: Redundant encoding with variance-aware rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Permute the feature index according to P(i) = (i + 4) mod 80
                permuted_index = self.permutation[feature_index]
                angle = self.rotation_scale * x[permuted_index]

                if feature_index < 25:
                    # For top 25 features: fixed RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26–80: apply cyclic rotations (RX, RY, RZ)
                    rotation_choice = (feature_index - 25) % 3
                    if rotation_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif rotation_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 2: Targeted Pairwise Local Entanglement
        # Apply CZ gates on the specific qubit pairs: (0,5), (1,6), (2,7), (3,8), and (4,9).
        targeted_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for control, target in targeted_pairs:
            qml.CZ(wires=[control, target])

        # Stage 3: Global Entanglement
        # Apply CZ gates across every distinct pair of qubits to form a complete entanglement graph.
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # Note: An optional normalization factor (N) is indicated in the design but omitted here,
        # as it does not affect measurement probabilities.
