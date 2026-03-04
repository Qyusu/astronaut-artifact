import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Simplified Single-Rotation Global Projection with Uniform Encoding feature map.

    This feature map implements the following steps:
      1. An initial layer of Hadamard gates is applied to all qubits to create an equal superposition.
      2. A fixed 10x80 projection matrix F (each element simulating PCA explained variance) is used to
         compute a single rotation angle for each qubit as: 
               θ_j = 2π * (sum_{i=1}^{80} F_{ji} * x_i).
      3. An R_y rotation gate is applied on each qubit based on the computed angle.
      4. A global entanglement stage is then applied using a fixed pattern of Controlled-Z (CZ) gates.
         Here, a ring topology is first implemented by connecting each qubit to its neighbor, and
         an additional layer connects each qubit with the qubit two steps ahead, thereby ensuring
         enhanced global connectivity.

    The resulting circuit is designed to encode an 80-dimensional input vector (from PCA-reduced MNIST data)
    into a 10-qubit state in a strictly linear, non-trainable manner.

    Args:
        n_qubits (int): Number of qubits in the circuit (expected to be 10 for the simulator).
        total_features (int): Dimensionality of the input data (default 80).
        F_matrix (np.ndarray, optional): Fixed projection matrix of shape (n_qubits, total_features).
                                         If not provided, a default matrix is generated.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, F_matrix: np.ndarray = None) -> None:
        """Initialize the Simplified Single-Rotation Global Projection with Uniform Encoding feature map.

        Args:
            n_qubits (int): Number of qubits available in the circuit (typically 10).
            total_features (int): Dimensionality of the input data (default 80).
            F_matrix (np.ndarray, optional): A fixed 10x80 projection matrix. If None, a default matrix is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # Initialize the projection matrix F of shape (n_qubits, total_features).
        # Each element is assumed to simulate the PCA explained variance. If not provided, generate a default matrix.
        if F_matrix is None:
            self.F: np.ndarray = np.linspace(0.5, 1.0, num=n_qubits * total_features).reshape((n_qubits, total_features))
        else:
            if F_matrix.shape != (n_qubits, total_features):
                raise ValueError(f"F_matrix must have shape ({n_qubits}, {total_features}).")
            self.F: np.ndarray = F_matrix

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        This function applies an initial Hadamard layer, encodes the 80-dimensional input vector into 10 rotation angles
        via a fixed projection matrix F, applies R_y rotations accordingly, and then introduces a global entanglement
        stage using a fixed pattern of Controlled-Z gates.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply Hadamard gate on all qubits to create an equal superposition
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute the projection angle for each qubit using the fixed projection matrix F
        # θ_j = 2π * ∑_{i=1}^{80} F_{ji} * x_i
        angles = np.zeros(self.n_qubits)
        for j in range(self.n_qubits):
            projection: float = np.dot(self.F[j, :], x)
            angles[j] = 2 * np.pi * projection

        # Step 3: Apply R_y rotation on each qubit with the computed angle
        for j in range(self.n_qubits):
            qml.RY(phi=angles[j], wires=[j])

        # Step 4: Global entanglement stage
        # First, create a ring of CZ gates by connecting each qubit to its neighbor
        for j in range(self.n_qubits):
            next_qubit: int = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Additional layer: connect each qubit with the qubit two steps ahead for enhanced global connectivity
        for j in range(self.n_qubits):
            next_qubit: int = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
