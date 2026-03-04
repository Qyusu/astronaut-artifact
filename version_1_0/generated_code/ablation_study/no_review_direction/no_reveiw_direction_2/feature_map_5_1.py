import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports if needed can be placed here


class Offset2RedundantEmbeddingFeatureMap(BaseFeatureMap):
    """
    Offset-2 Redundant Embedding with Triple Global CZ Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input onto a 10-qubit system using a dual redundant
    embedding strategy. Each feature x[i] is embedded onto two qubits: one using qubit (i mod 10) and another using
    qubit ((i+2) mod 10). 

    For each feature x[i]:
      - If i (1-indexed) is in the range 1–25 (i.e. 0–24 in 0-indexing), a fixed RX rotation is applied with an angle of π*x[i].
      - If i is in the range 26–80 (i.e. 25–79 in 0-indexing), the rotation axis is chosen cyclically among RX, RY, and RZ,
        also with an angle of π*x[i].

    After these local encodings, three consecutive rounds of complete graph CZ gate entanglement are applied across all qubits,
    which helps capture complex high-order correlations between qubits.
    
    Optional adaptive error mitigation or dynamic entanglement scheduling can be integrated externally to further enhance
    performance on noisy hardware.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Offset-2 Redundant Embedding feature map.

        Args:
            n_qubits (int): Number of qubits. The design is independent of qubit count, but intended for a 10-qubit simulator.
            rotation_scale (float, optional): Scale factor for rotation angles. Each rotation uses angle = π * feature_value. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Build a mapping from each qubit to the set of feature indices embedded on that qubit.
        # For each feature index i, the encoding is applied on:
        #   - qubit (i mod n_qubits)
        #   - qubit ((i+2) mod n_qubits)
        self.qubit_features = {}
        for q in range(self.n_qubits):
            features_for_q = []
            for i in range(self.n_features):
                if (i % self.n_qubits == q) or (((i + 2) % self.n_qubits) == q):
                    features_for_q.append(i)
            features_for_q.sort()
            self.qubit_features[q] = features_for_q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit consists of two main parts:
          1. Local Encoding:
             For each qubit q, for every feature index i assigned to it, apply a rotation gate with angle
             = rotation_scale * x[i] (i.e., π * x[i]).
             - For features with indices 0 to 24 (dominant variance), apply RX.
             - For features with indices 25 to 79, apply rotations cyclically in the order RX, RY, RZ.

          2. Global Entanglement:
             Apply three consecutive rounds of complete graph CZ entangling gates across all distinct qubit pairs.

        Args:
            x (np.ndarray): Input data array of shape (80,), with each value normalized to [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Step 1: Local Encoding with Variance-Aware Rotation Assignments
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Compute the rotation angle: π * x[feature_index]
                angle = self.rotation_scale * x[feature_index]

                # For dominant features (indices 0 to 24), use a fixed RX rotation
                if feature_index < 25:
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 25 to 79, choose the rotation axis cyclically among RX, RY, and RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Step 2: Triple Global Entanglement using CZ gates
        for _ in range(3):
            # Apply CZ between every distinct pair of qubits (complete graph entanglement)
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CZ(wires=[control, target])

        # Note: Optional error mitigation strategies (e.g., zero-noise extrapolation) or dynamic entanglement
        # scheduling based on hardware calibration can be integrated externally.
