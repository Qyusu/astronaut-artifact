import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class CyclicPermutationSplitEntanglementFeatureMap(BaseFeatureMap):
    """
    Cyclic Permutation with 0.92π Scaling and Split Global-Local Entanglement feature map.

    This feature map performs the following steps:
      1. Applies a cyclic permutation to the 80-dimensional input, where the permutation is defined as:
         P(i) = (i + 3) mod 80.
      2. Redundantly encodes the permuted features onto two qubits per feature by mapping each feature index i
         to qubit (i mod 10) and qubit ((i + 1) mod 10).
      3. Encodes the features using variance-aware rotations with a scaling factor of 0.92·π:
         - For feature indices 0–24 (features 1–25), an RX rotation is applied.
         - For feature indices 25–79 (features 26–80), rotations are applied in a cyclic pattern among RX, RY, and RZ.
      4. Implements split entanglement:
         - A local entanglement layer using CZ gates is applied between predefined qubit pairs: (0,5), (1,6), (2,7), (3,8), and (4,9).
         - A global entanglement layer via a complete graph of CZ gates is then applied to connect every distinct pair of qubits.

    Note:
      - Although the design does not depend on the number of qubits, it is intended to run on a 10-qubit simulator.
      - No measurement operations are included in this feature map.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.92 * np.pi) -> None:
        """
        Initialize the Cyclic Permutation with 0.92π Scaling and Split Global-Local Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The design is intended for a 10-qubit simulator.
            rotation_scale (float, optional): Scaling factor for the rotation angles. Default is 0.92·π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Define the cyclic permutation: P(i) = (i + 3) mod 80
        self.permutation = np.array([ (i + 3) % self.n_features for i in range(self.n_features) ])

        # Map each qubit to the set of feature indices that will be redundantly encoded on it.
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
        Construct the quantum circuit for the cyclic permutation and split entanglement feature map.

        The circuit performs the following steps:
          1. Permutation: The input x is rearranged using the cyclic permutation P(i) = (i+3) mod 80.
          2. Redundant encoding with variance-aware rotations: For each qubit q, apply rotations for all feature indices i
             satisfying (i mod 10 == q) or ((i+1) mod 10 == q) using the permuted feature value.
             - If i is in [0, 24] (features 1–25), apply an RX rotation with angle = 0.92·π·x_{P(i)}.
             - If i is in [25, 79] (features 26–80), apply rotations in a cyclic order among RX, RY, and RZ determined by (i - 25) mod 3.
          3. Local entanglement: Apply CZ gates between predefined qubit pairs: (0,5), (1,6), (2,7), (3,8), and (4,9).
          4. Global entanglement: Apply CZ gates between every distinct pair of qubits (complete graph) to capture non-local correlations.

        Args:
            x (np.ndarray): Input data array of shape (80,), with each value normalized to the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1 & 2: Permutation and redundant encoding with variance-aware rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Get the permuted feature value
                permuted_index = self.permutation[feature_index]
                angle = self.rotation_scale * x[permuted_index]

                if feature_index < 25:
                    # For features 1–25 (indices 0 to 24), always use RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26–80 (indices 25 to 79), use a cyclic sequence among RX, RY, and RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 3: Local entanglement - apply CZ gates between predefined qubit pairs
        local_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for (q1, q2) in local_pairs:
            qml.CZ(wires=[q1, q2])

        # Stage 4: Global entanglement - apply CZ gates for every distinct pair of qubits (complete graph)
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # The quantum circuit is now fully constructed with cyclic permutation, redundant encoding,
        # and split global-local entanglement.