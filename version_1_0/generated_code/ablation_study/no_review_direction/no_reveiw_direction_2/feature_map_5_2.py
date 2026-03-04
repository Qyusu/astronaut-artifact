import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class ScaledAmplitudeRedundantEmbeddingFeatureMap(BaseFeatureMap):
    """
    Scaled-Amplitude Redundant Embedding with Single Global CZ Entanglement feature map.

    This feature map encodes an 80-dimensional input (from PCA reduction) onto a quantum circuit with a qubit count that is independent
    of the design (in this case executed on a 10-qubit simulator). Each feature x[i] is redundantly embedded onto two qubits:
      - one on qubit (i mod n_qubits)
      - and another on qubit ((i+1) mod n_qubits)
    
    The rotational encoding is variance-aware:
      - For features with indices 0 to 24 (high variance), an RX rotation is applied with angle = 0.95 * π * x[i].
      - For features with indices 25 to 79 (lower variance), rotations are applied in a cyclic sequence of RX, RY, and RZ according to
        (i - 25) mod 3, also with angle = 0.95 * π * x[i].
    
    After local rotations, a single round of global entanglement using a complete graph of Controlled-Z (CZ) gates is applied
    to capture global correlations among qubits.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.95 * np.pi) -> None:
        """
        Initialize the Scaled-Amplitude Redundant Embedding feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of qubit count, it is executed on a 10-qubit simulator.
            rotation_scale (float, optional): Scaling factor for rotation angles. Each rotation uses angle = rotation_scale * x[i]. Default is 0.95 * π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80

        # Mapping from each qubit to the set of feature indices that are embedded onto that qubit.
        # Each feature index i is redundantly encoded on:
        #    - qubit (i mod n_qubits)
        #    - qubit ((i + 1) mod n_qubits)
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

        The circuit consists of two parts:
          1. Local Encoding:
             For each qubit q, apply rotations for each feature i encoded on that qubit.
             - For features 0 to 24 (dominant variance): apply RX with angle = rotation_scale * x[i].
             - For features 25 to 79: apply rotations chosen cyclically among RX, RY, and RZ with angle = rotation_scale * x[i].

          2. Global Entanglement:
             Apply a single round of complete graph Controlled-Z (CZ) gates to entangle all qubits.

        Args:
            x (np.ndarray): Input data array of shape (80,), with each value normalized to [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Step 1: Local Encoding with Variance-Aware Rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Compute the rotation angle as scaled value
                angle = self.rotation_scale * x[feature_index]

                if feature_index < 25:
                    # High variance features: use RX rotation exclusively
                    qml.RX(phi=angle, wires=[q])
                else:
                    # Lower variance features: choose rotation axis cyclically among RX, RY, and RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Step 2: Global Entanglement using a single complete graph of CZ gates
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # Note: Further error mitigation or adaptive entanglement scheduling could be applied externally if needed.
