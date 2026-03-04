import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class HybridEntanglementFineTunedFeatureMap(BaseFeatureMap):
    """
    Hybrid Entanglement with Fine-tuned 0.95π Scaling feature map.

    This feature map performs the following steps:
      1. Reorders the 80-dimensional PCA output via a fixed permutation based on variance ranking
         to ensure high-variance features are evenly distributed across the 10-qubit register.
      2. Redundantly encodes each feature onto two qubits: one copy on qubit (i mod 10) and another on qubit ((i+1) mod 10).
      3. Embeds the features using variance-aware rotations:
         - Features 1–25 (indices 0 to 24) are embedded using an RX rotation.
         - Features 26–80 (indices 25 to 79) are embedded using a cyclic sequence of rotations (RX, RY, RZ).
         In all cases, the rotation angle is set to 0.95·π multiplied by the corresponding feature value.
      4. Applies a two-tier entanglement scheme:
         - A local entanglement layer connecting adjacent qubits in a ring topology via CZ gates.
         - A global entanglement layer, implemented as a complete graph of CZ gates, connecting all qubit pairs.

    The design is non-trainable and aims to balance circuit depth and noise robustness.
    Although the strategy does not depend on the number of qubits, it is intended to run on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.95 * np.pi) -> None:
        """
        Initialize the Hybrid Entanglement with Fine-tuned 0.95π Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. The circuit is designed for a 10-qubit simulator.
            rotation_scale (float, optional): Scaling factor for the rotation angles. Default is 0.95·π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Define a fixed permutation for the feature indices based on variance ranking.
        # Here, we choose a simple permutation: for i in range(80), use P(i) = (7 * i) mod 80.
        # The constant 7 is chosen because it is coprime with 80, ensuring a full permutation.
        self.permutation = np.array([(7 * i) % self.n_features for i in range(self.n_features)])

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
        Construct the quantum circuit for the hybrid entanglement feature map.

        The circuit performs the following steps:
          1. Permutation: The 80-dimensional input x is rearranged using the fixed permutation based on variance ranking.
          2. Redundant encoding with variance-aware rotations: For each qubit q, apply rotations for all feature indices i
             satisfying (i mod 10 == q) or ((i+1) mod 10 == q).
             - If i is in [0, 24], apply an RX rotation with angle = 0.95·π·x_{P(i)}.
             - If i is in [25, 79], apply rotations in a cyclic order among RX, RY, and RZ determined by (i - 25) mod 3.
          3. Local entanglement: Apply CZ gates between adjacent qubits in a ring topology (i.e., connect qubit q with (q+1) mod 10).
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
                    # For features 26–80 (indices 25 to 79), use a cyclic sequence: RX, RY, RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 3: Local entanglement - apply CZ gates between adjacent qubits in a ring topology
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Stage 4: Global entanglement - apply CZ gates for every distinct pair of qubits (complete graph)
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # The quantum circuit is constructed with redundant feature encoding and two-tier entanglement.