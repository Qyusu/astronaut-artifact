import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class LocalEnhancedRedundantEmbeddingFeatureMap(BaseFeatureMap):
    """
    Local-Enhanced Redundant Embedding with 0.97π Scaling feature map.

    This feature map encodes an 80-dimensional input (from PCA reduction) onto a 10-qubit register by redundantly embedding each feature onto two qubits:
      - The first copy is encoded in qubit (i mod 10).
      - The second copy is encoded in qubit ((i + 1) mod 10).

    For the rotational encoding, a variance-aware strategy is utilized:
      - For features with indices 1–25 (i.e., indices 0 to 24 in 0-indexing), an RX rotation is applied with angle = 0.97 * π * x[i].
      - For features with indices 26–80 (i.e., indices 25 to 79 in 0-indexing), rotations are applied in a cyclic manner among RX, RY, and RZ, each with the same scaled angle.

    After the redundant rotations, the circuit applies a hierarchical entanglement structure:
      1. A local entanglement layer that applies CZ gates between neighboring qubits in a ring topology.
      2. A global entanglement layer that applies CZ gates on every pair of qubits (complete graph).

    The ensemble of these operations produces a robust and discriminative feature map for QSVM classification.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.97 * np.pi) -> None:
        """
        Initialize the Local-Enhanced Redundant Embedding feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design does not depend on the number of qubits, it will be executed on a 10-qubit simulator.
            rotation_scale (float, optional): Scaling factor for the rotation angles. Default is 0.97·π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Map each qubit to the set of feature indices assigned to it.
        # Each feature i is redundantly embedded onto two qubits: (i mod n_qubits) and ((i+1) mod n_qubits).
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

        The circuit comprises three stages:
          1. Local Encoding with Variance-Aware Redundant Rotations:
             For each qubit, apply all rotations corresponding to features mapped onto that qubit.
             - For features with indices 0 to 24 (high variance), use RX rotation.
             - For features with indices 25 to 79, use cyclic rotations RX, RY, RZ determined by (feature_index - 25) mod 3.
             All rotations use the angle = 0.97·π·x[i].

          2. Local Entanglement Layer:
             Apply CZ gates between neighboring qubits in a ring topology (i.e., qubit q with qubit (q+1) mod n_qubits).

          3. Global Entanglement Layer:
             Apply CZ gates on every pair of qubits (complete graph) to capture high-order correlations.

        Args:
            x (np.ndarray): Input data array of shape (80,), with each value normalized to the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1: Local Encoding with redundant variance-aware rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Compute the scaled rotation angle
                angle = self.rotation_scale * x[feature_index]
                
                if feature_index < 25:
                    # For features 1–25 (0-indexed: 0 to 24), apply RX rotation.
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26–80 (0-indexed: 25 to 79), apply rotations cyclically among RX, RY, and RZ.
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 2: Local Entanglement - apply CZ gates between neighboring qubits in a ring topology
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Stage 3: Global Entanglement - apply CZ gates for every pair of qubits (complete graph)
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # The circuit now encodes the input data and entangles the qubits locally and globally.