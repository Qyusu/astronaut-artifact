import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformScalingFeatureMap(BaseFeatureMap):
    """
    Uniform Scaling with Tuned Rotation Angles and Two-Round Global CZ Entanglement feature map.

    This feature map encodes an 80-dimensional normalized PCA-reduced input onto a 10-qubit system using a dual redundant
    encoding strategy. Each feature is mapped onto two qubits: one on qubit (i mod n_qubits) and the other on qubit ((i+1) mod n_qubits).

    For each feature x[i]:
      - If i <= 25 (high-variance features), a fixed RX rotation is applied with an angle of (π/2 * x[i]).
      - If i > 25 (lower-variance features), the rotation axis is selected cyclically among RX, RY, and RZ, also using the angle (π/2 * x[i]).

    After the local encoding, the circuit applies two successive rounds of global entanglement via a complete graph of CZ gates
    over all distinct pairs of qubits. This induces high-order correlations while avoiding over-entanglement.

    An optional adaptive error mitigation strategy (e.g., Bit Flip Tolerance) can be integrated in post-processing.
    """

    def __init__(self, n_qubits: int, scaling_factor: float = np.pi / 2) -> None:
        """
        Initialize the Uniform Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of qubit count, it is intended to run on 10 qubits.
            scaling_factor (float, optional): Scaling factor for the rotation angles. Defaults to π/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor
        self.n_features: int = 80

        # Map each qubit to the list of feature indices encoded on it using dual redundant encoding
        # Each feature i is encoded on qubit (i mod n_qubits) and qubit ((i+1) mod n_qubits)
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

        The circuit consists of two main parts:
          1. Local Encoding:
             For each feature x[i] mapped to a qubit, apply a rotation gate with angle (scaling_factor * x[i]).
             - For i <= 25, use a fixed RX rotation.
             - For i > 25, cycle through RX, RY, and RZ rotations.

          2. Global Entanglement:
             Apply two rounds of CZ entanglement across all distinct pairs of qubits (complete graph configuration).

        Args:
            x (np.ndarray): Input data array of shape (80,), with each value in [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Step 1: Local Encoding with Tuned Rotation Angles
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Calculate the rotation angle with the tuned scaling factor (π/2 * x[i])
                angle = self.scaling_factor * x[feature_index]
                
                # High-variance features: use RX exclusively
                if feature_index <= 25:
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For i > 25, choose the rotation axis cyclically among RX, RY, and RZ
                    axis_choice = (feature_index - 26) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Step 2: Global Entanglement with Two Rounds of Complete Graph CZ Gates
        for _ in range(2):
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CZ(wires=[control, target])

        # Optional: Adaptive error mitigation strategies such as Bit Flip Tolerance can be applied in post-processing to enhance noise resilience.
