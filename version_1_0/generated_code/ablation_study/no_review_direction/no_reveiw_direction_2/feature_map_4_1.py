import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualRedundantEmbeddingFeatureMap(BaseFeatureMap):
    """
    Dual Redundant Embedding with Two-Round Global CZ Entanglement feature map.

    In this design, the 80-dimensional normalized PCA data is embedded onto a 10-qubit system by redundantly encoding each feature onto two qubits:
      - One copy is encoded on qubit (i mod 10)
      - Another copy is encoded on qubit ((i+1) mod 10)

    For each feature x[i]:
      - If i <= 25, indicating high-variance components, an RX rotation is applied.
      - If i > 25, a cyclic pattern among RX, RY, and RZ rotations is used.
    Each rotation uses an angle of π * x[i].

    After local rotations, two successive rounds of global entanglement are applied. In each round, a complete graph of CZ gates is applied
    over all qubit pairs. Note that although CZ gates commute and can be applied in parallel to reduce circuit depth on hardware,
    here they are applied sequentially for clarity.

    The input x must be an 80-dimensional NumPy array with values normalized to [0, 1].
    """

    def __init__(self, n_qubits: int, pi_multiplier: float = np.pi) -> None:
        """
        Initialize the Dual Redundant Embedding feature map.

        Args:
            n_qubits (int): Number of qubits. The design is independent of the qubit count, but a 10-qubit system is expected for 80 features.
            pi_multiplier (float, optional): Multiplier for the rotation angles. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.pi_multiplier: float = pi_multiplier
        self.n_features: int = 80

        # Precompute a mapping from each qubit to the list of feature indices that will be encoded on it.
        # Each feature i is redundantly encoded on two qubits:
        #   - one on qubit (i mod n_qubits)
        #   - another on qubit ((i + 1) mod n_qubits)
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
        Create the quantum circuit for the feature map.

        The circuit performs the following operations:
          1. Local Encoding:
             For each qubit, apply rotations for every feature that is mapped to it. The rotation angle is π * x[i].
             - For features with index i <= 25, an RX rotation is applied exclusively.
             - For features with index i > 25, the rotation axis is selected in a cyclic pattern among RX, RY, and RZ.
          2. Global Entanglement:
             Two rounds of global entanglement are applied. In each round, a complete graph of CZ gates is executed over all
             pairs of distinct qubits. Although CZ gates commute and may be applied in parallel on actual hardware,
             they are sequentially applied here for clarity.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to [0, 1].
        """
        # Validate the input dimension
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}.")

        # Step 1: Local Encoding using rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Calculate the rotation angle as π * x[feature_index]
                angle = self.pi_multiplier * x[feature_index]
                
                # For high-variance components (i <= 25) use RX exclusively
                if feature_index <= 25:
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For i > 25, choose the rotation axis cyclically among RX, RY, RZ
                    axis_choice = (feature_index - 26) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Step 2: Two rounds of Global Entanglement using complete graph of CZ gates
        for _ in range(2):
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CZ(wires=[control, target])
