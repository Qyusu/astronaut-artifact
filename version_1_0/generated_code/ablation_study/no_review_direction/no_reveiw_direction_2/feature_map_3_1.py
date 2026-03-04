import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OffsetRedundantEncodingFeatureMap(BaseFeatureMap):
    """
    Offset Redundant Encoding with Extended Rx and Triple Global Entanglement feature map.

    In this design, each feature x[i] from the 80-dimensional PCA-reduced MNIST data is redundantly encoded onto two qubits using a modified mapping:
      - One assignment to qubit (i mod n_qubits)
      - One assignment to qubit ((i + 5) mod n_qubits)

    For features with indices i <= 25, the encoding is performed via an Rx rotation, emphasizing high-variance components.
    For features with indices i > 25, a cyclic sequence of Rx, Ry, and Rz rotations is employed to introduce variation.
    Each rotation gate applies an angle equal to π multiplied by a variance scaling factor (s[i], defaulting to 1) and the normalized feature value x[i].

    After the local rotations are applied, the circuit applies three rounds of global entanglement, each realized through a complete graph of CZ gates across all qubits,
    to capture intricate inter-feature correlations.

    Note:
        - Although the design is device-size independent, the generated code will be executed on a 10-qubit simulator.
        - The input x must be an 80-dimensional NumPy array with values normalized to [0.0, 1.0].
    """

    def __init__(self, n_qubits: int, pi_multiplier: float = np.pi, scaling_factors: np.ndarray = None) -> None:
        """
        Initialize the Offset Redundant Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For the 80-dimensional input, a 10-qubit system is assumed.
            pi_multiplier (float, optional): Multiplier for scaling the rotation angles. Defaults to np.pi.
            scaling_factors (np.ndarray, optional): A 1D NumPy array of length 80 containing the variance scaling factors for each feature.
                If not provided, it defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.pi_multiplier: float = pi_multiplier

        # Total number of features (after PCA reduction)
        self.n_features: int = 80
        
        # If scaling_factors not provided, default to ones
        if scaling_factors is None:
            self.scaling_factors = np.ones(self.n_features)
        else:
            if scaling_factors.shape[0] != self.n_features:
                raise ValueError(f"scaling_factors must be of length {self.n_features}")
            self.scaling_factors = scaling_factors

        # Prepare mapping from qubit to the list of features that will be encoded onto it.
        # For each qubit q, include feature index i if (i mod n_qubits == q) or (((i+5) mod n_qubits) == q).
        self.qubit_features = {}
        for q in range(self.n_qubits):
            features_q = []
            for i in range(self.n_features):
                if (i % self.n_qubits == q) or (((i + 5) % self.n_qubits) == q):
                    features_q.append(i)
            features_q.sort()
            self.qubit_features[q] = features_q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The circuit applies local rotations on each qubit based on the features mapped to it:
          - For each feature index i assigned to a qubit q, the rotation angle is computed as: pi_multiplier * s[i] * x[i]
          - If i <= 25, an RX rotation is applied.
          - If i > 25, a cyclic sequence of rotations (RX, RY, RZ) is applied based on (i - 26) mod 3.

        After all local rotations, three rounds of global entanglement are applied.
        Each entanglement round applies a complete graph of CZ gates across all qubits.

        Args:
            x (np.ndarray): Input data of shape (80,). Each value is normalized to the range [0.0, 1.0].
        """
        
        # Validate input dimensions
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}.")

        # Local encoding: apply rotations on each qubit in the order of ascending feature indices
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Compute the rotation angle with the scaling factor
                angle = self.pi_multiplier * self.scaling_factors[feature_index] * x[feature_index]
                
                # For features indexed 0 to 25 (inclusive), use RX rotation
                if feature_index <= 25:
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features with index > 25, use cyclic pattern: RX, RY, RZ
                    axis_choice = (feature_index - 26) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Global entanglement: Apply three rounds of complete CZ entanglement among all qubits
        for _ in range(3):
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CZ(wires=[control, target])
