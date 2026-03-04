import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingPermutationEntanglementFeatureMap(BaseFeatureMap):
    """
    Overlapping Permutation Entanglement with Variance-based Axis Assignment feature map.

    In this design, each feature x_i from the 80-dimensional PCA-reduced MNIST input is redundantly encoded on two qubits:
      - x_i is mapped to qubit (i mod n_qubits)
      - x_i is also mapped to qubit ((i + 1) mod n_qubits)

    For the axis assignment, a fixed rule is applied:
      - For features with global indices 0 through 19 (i.e., corresponding to features 1 through 20),
        the embedding is done using only RX rotations.
      - For features with indices 20 and above, the rotation axis is chosen in a cyclic order: RX, RY, then RZ.

    To ensure reproducibility and mitigate non-commutativity issues when multiple rotations are applied to the same qubit,
    the rotations on each qubit are applied in ascending order of their feature indices.

    After the local rotation encoding, two successive rounds of global entanglement are applied via a complete graph
    of controlled-Z (CZ) gates. This entanglement layer enhances the capacity of the quantum kernel to capture
    correlations among qubits.

    Note:
      - Although the design is independent of the number of qubits, the simulator will be configured with 10 qubits.
      - The input data x must be an 80-dimensional NumPy array with values normalized to [0.0, 1.0].
    """

    def __init__(self, n_qubits: int, pi_multiplier: float = np.pi) -> None:
        """
        Initialize the Overlapping Permutation Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For the 80-dimensional input, a 10-qubit system is assumed.
            pi_multiplier (float, optional): Multiplier for scaling the rotation angles. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.pi_multiplier: float = pi_multiplier
        
        # Total number of PCA-reduced features is fixed at 80
        self.n_features: int = 80
        
        # Pre-calculate the mapping from each qubit to the list of feature indices that will be encoded on it.
        # For each qubit q, we define S(q) as the set of feature indices such that:
        #   (i mod n_qubits == q) OR ((i + 1) mod n_qubits == q)
        # The rotations will be applied in ascending order of the feature indices.
        self.qubit_features = {}
        for q in range(self.n_qubits):
            features_q = []
            for i in range(self.n_features):
                if (i % self.n_qubits == q) or (((i + 1) % self.n_qubits) == q):
                    features_q.append(i)
            features_q.sort()
            self.qubit_features[q] = features_q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The circuit performs the following operations:
          1. For each qubit q, apply rotation gates for all features i in S(q) in ascending order of feature index.
             - If i < 20, apply an RX rotation with angle (pi_multiplier * x[i]).
             - If i >= 20, apply a rotation with a cyclic axis assignment determined by (i - 20) mod 3:
                 * 0 -> RX
                 * 1 -> RY
                 * 2 -> RZ
          2. Apply two rounds of global entanglement via a complete graph of CZ gates across all qubits.

        Args:
            x (np.ndarray): Input data of shape (80,). Each value is normalized to the range [0.0, 1.0].
        """
        
        # Validate input dimension
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}.")

        # Local encoding: apply rotation gates to each qubit based on the assigned features
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                angle = self.pi_multiplier * x[feature_index]
                
                # For high-variance features (indices 0 to 19), use only RX rotations
                if feature_index < 20:
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features with indices >= 20, use cyclic assignment among RX, RY, and RZ
                    axis_choice = (feature_index - 20) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])
        
        # Global entanglement: apply two rounds of complete CZ entanglement across all qubits
        for _ in range(2):
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CZ(wires=[control, target])
