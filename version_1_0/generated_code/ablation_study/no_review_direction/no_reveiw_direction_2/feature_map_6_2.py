import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PermutationEnhancedRedundantEmbeddingFeatureMap(BaseFeatureMap):
    """
    Permutation-Enhanced Redundant Embedding with 0.93π Scaling feature map.

    This feature map first reorders the 80 PCA-reduced features according to a fixed permutation function P to ensure that high-variance components are evenly distributed across the quantum register.
    Then, each feature is redundantly encoded onto two qubits: the first copy is mapped to qubit (i mod 10) and the second copy to qubit ((i+1) mod 10).

    The rotational encoding is variance-aware:
      - For features 1–25 (0-indexed: 0 to 24), an RX rotation is applied with an angle given by 0.93·π·x_{P(i)}.
      - For features 26–80 (0-indexed: 25 to 79), a cyclic sequence of rotations (Rx, Ry, Rz) is applied, determined by (i - 25) mod 3.

    Finally, a global entanglement layer is added by applying CZ gates between every pair of qubits (complete graph) to capture high-order correlations across the register.

    Note: Although the design does not depend on the number of qubits, it will be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.93 * np.pi) -> None:
        """
        Initialize the Permutation-Enhanced Redundant Embedding feature map.

        Args:
            n_qubits (int): Number of qubits. The circuit is designed to run on a 10-qubit simulator.
            rotation_scale (float, optional): Scaling factor for the rotation angles. Default is 0.93·π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Define a fixed permutation function P for the feature indices.
        # Here we use a simple permutation: for i in range(80), P(i) = (7*i) mod 80.
        # The multiplier 7 is chosen because 7 and 80 are coprime, ensuring a full permutation.
        self.permutation = np.array([(7 * i) % self.n_features for i in range(self.n_features)])

        # Map each qubit to the set of feature indices that are redundantly encoded on it.
        # Each feature i is encoded on qubit (i mod n_qubits) and on qubit ((i+1) mod n_qubits).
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
        Construct the quantum circuit for the feature map.

        The circuit consists of the following steps:
          1. Permutation of the input features: the 80-dimensional input x is permuted using the fixed permutation P.
          2. Redundant encoding: For each qubit q, apply rotations for all feature indices i that meet (i mod 10 == q or (i+1) mod 10 == q).
             - For features with indices 0 to 24 (corresponding to the high-variance components), apply an RX rotation with angle = 0.93·π·x_{P(i)}.
             - For features with indices 25 to 79, apply rotations in a cyclic order among RX, RY, and RZ, determined by (i - 25) mod 3.
          3. Global entanglement: Apply CZ gates between every pair of qubits (complete graph) to capture high-order correlations.

        Args:
            x (np.ndarray): Input data array of shape (80,), with each value normalized to the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1 & 2: Permutation and redundant encoding with variance-aware rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Use the permuted feature value: x[self.permutation[feature_index]]
                angle = self.rotation_scale * x[self.permutation[feature_index]]
                
                if feature_index < 25:
                    # For features 1–25 (0-indexed: 0 to 24), always use RX
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26–80 (0-indexed: 25 to 79), use a cyclic sequence among RX, RY, and RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 3: Global entanglement - apply CZ gates for every pair of qubits (complete graph)
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # The quantum circuit is now constructed with permuted, redundancy-enhanced encoding and global entanglement.