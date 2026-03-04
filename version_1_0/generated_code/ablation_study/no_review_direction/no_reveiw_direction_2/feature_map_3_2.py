import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalOverlappingEncodingFeatureMap(BaseFeatureMap):
    """
    Hierarchical Overlapping Encoding with Local and Triple Global Entanglement feature map.

    In this design, each feature x[i] from the 80-dimensional PCA-reduced MNIST data is redundantly encoded onto two qubits using a modified mapping:
      - One copy is encoded on qubit (i mod n_qubits)
      - Another copy is encoded on qubit ((i+5) mod n_qubits)

    The rotation assignment is variance-aware. For features 1 to 25 (i.e. indices 0 to 24), the encoding is performed exclusively
    using RX rotations. For features 26 to 80 (indices 25 to 79), a cyclic pattern among RX, RY, and RZ rotations is applied.
    Each rotation gate applies an angle equal to π multiplied by the (optionally scaled) feature value.

    After the local rotations, a two-step entanglement process is performed:
      1. A local entanglement layer is applied between qubit pairs that are likely to share redundant information.
         For a 10-qubit system, these pairs are (q, (q+5) mod 10) for q=0,...,4.
      2. Three rounds of global entanglement are then applied using a complete graph of CZ gates across all qubits.

    This design is non-trainable and independent of the underlying qubit count, though it is intended to run on a 10-qubit simulator.
    The input x must be an 80-dimensional NumPy array with values normalized to [0, 1].
    """

    def __init__(self, n_qubits: int, pi_multiplier: float = np.pi, scaling_factors: np.ndarray = None) -> None:
        """
        Initialize the Hierarchical Overlapping Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is qubit-count independent, a 10-qubit system is expected for the 80-dimensional input.
            pi_multiplier (float, optional): Multiplier for scaling the rotation angles. Defaults to np.pi.
            scaling_factors (np.ndarray, optional): A 1D array of length 80 containing variance scaling factors for each feature.
                If not provided, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.pi_multiplier: float = pi_multiplier
        
        # Total number of features (after PCA reduction)
        self.n_features: int = 80

        # Set scaling factors; if not provided, use ones
        if scaling_factors is None:
            self.scaling_factors = np.ones(self.n_features)
        else:
            if scaling_factors.shape[0] != self.n_features:
                raise ValueError(f"scaling_factors must be of length {self.n_features}")
            self.scaling_factors = scaling_factors

        # Prepare mapping from each qubit to the list of feature indices that will be encoded on it.
        # Each feature i is encoded on qubit (i mod n_qubits) and also on qubit ((i+5) mod n_qubits).
        self.qubit_features = {}
        for q in range(self.n_qubits):
            features_for_q = []
            for i in range(self.n_features):
                if (i % self.n_qubits == q) or (((i + 5) % self.n_qubits) == q):
                    features_for_q.append(i)
            features_for_q.sort()
            self.qubit_features[q] = features_for_q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The circuit encodes the input features via local rotations and then applies a layered entanglement strategy:

          1. Local Rotations:
             For each qubit q, for every feature i mapped to it, a rotation is applied with angle = π * scaling_factor[i] * x[i].
             
             - For features with index 0 to 24 (features 1 to 25), an RX rotation is used.
             - For features with index 25 to 79 (features 26 to 80), a cyclic pattern of rotations is applied:
                 axis_choice = (i - 25) mod 3 determines the axis:
                     0 -> RX
                     1 -> RY
                     2 -> RZ

          2. Local Entanglement:
             A CZ gate is applied between qubit pairs that likely share redundant information.
             For a 10-qubit configuration, this is performed for q in 0 to n_qubits//2 - 1, pairing qubit q with qubit (q + n_qubits//2).

          3. Global Entanglement:
             Three rounds of global entanglement are then applied. In each round, a CZ gate is applied for every pair of distinct qubits,
             forming a complete graph.

        Args:
            x (np.ndarray): Input data of shape (80,), where each element is normalized to [0, 1].
        """
        # Validate input dimensions
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}.")

        # Step 1: Local Encoding with Rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Compute the rotation angle
                angle = self.pi_multiplier * self.scaling_factors[feature_index] * x[feature_index]
                
                # For features 1 to 25 (indices 0-24), use RX rotation exclusively
                if feature_index < 25:
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26 to 80 (indices 25-79), apply cyclic rotation: RX, RY, RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Step 2: Local Entanglement Layer
        # Apply CZ gates between qubit pairs that share redundant feature encoding.
        # For a 10-qubit device, pair each qubit q with qubit (q + n_qubits//2) for q in 0 to n_qubits//2 - 1.
        for q in range(self.n_qubits // 2):
            partner = (q + self.n_qubits // 2) % self.n_qubits
            qml.CZ(wires=[q, partner])

        # Step 3: Global Entanglement (Three rounds of complete CZ entanglement)
        for _ in range(3):
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CZ(wires=[control, target])
