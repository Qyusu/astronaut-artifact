import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed


class ParallelMultiAngleEncodingMap(BaseFeatureMap):
    """Parallel Multi-Angle Encoding Map feature map.

    This feature map projects the complete 80-dimensional input onto each qubit by assigning
    a predetermined weight vector w_i (of dimension 80) to each qubit. For each qubit i, the rotation
    angle is computed as θ_i = π * (w_iᵀ x) and an RY rotation is applied. A subsequent entanglement
    layer, implemented with CZ gates arranged in a ring topology, mixes the qubit states.

    It is assumed that the input x has been pre-normalized via a fixed linear transformation.

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10).
        feature_scale (float): Scaling factor for the rotation angles (default: π).
        weights (np.ndarray): Predetermined weight matrix of shape (n_qubits, 80); if None, randomly generated with values in [-1, 1].
    """

    def __init__(self, n_qubits: int = 10, feature_scale: float = np.pi, weights: np.ndarray = None) -> None:
        """Initialize the Parallel Multi-Angle Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            feature_scale (float): Scaling factor for the rotation angles (default: π).
            weights (np.ndarray): Predetermined weight matrix of shape (n_qubits, 80).
                If None, weights are generated randomly with values in [-1, 1].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.feature_scale = feature_scale

        # Set or generate predetermined weight vectors for each qubit
        if weights is None:
            # Generate random weights in the interval [-1, 1] for each qubit, each weight vector has dimension 80
            self.weights = np.random.uniform(low=-1.0, high=1.0, size=(n_qubits, 80))
        else:
            # Validate the shape of provided weights
            if weights.shape != (n_qubits, 80):
                raise ValueError(f"Weights must have shape ({n_qubits}, 80), but got {weights.shape}.")
            self.weights = weights

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Parallel Multi-Angle Encoding Map feature map.

        The complete 80-dimensional input x is encoded onto each qubit using a linear projection
        with predetermined weight vectors. For each qubit i, an RY rotation is applied with the
        angle computed as θ_i = π * (w_iᵀ x). After the rotations, an entanglement layer with CZ gates
        arranged in a ring topology is applied.

        Args:
            x (np.ndarray): Input data vector with 80 elements.
        """
        # Validate that the input vector has 80 dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Apply RY rotation on each qubit based on the respective weighted dot product
        for i in range(self.n_qubits):
            # Compute the dot product between the weight vector and the input
            dot_product = np.dot(self.weights[i], x)
            angle = self.feature_scale * dot_product
            qml.RY(phi=angle, wires=i)

        # Apply the entanglement layer using a ring of CZ gates
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, target])
