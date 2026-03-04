import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """Global Linear Projection with Uniform Entanglement feature map.

    In this design, each qubit is driven by a globally computed rotation angle obtained from the inner product of the
    full 80-dimensional input vector with a fixed, non-trainable weight vector. A fixed weight matrix W of shape
    (n_qubits, 80) holds these weight vectors (by row). The rotation angle for qubit i is computed as:

        φ_i = s * (Σ_{j=1}^{80} W[i,j] * x_j)

    where s is a fixed scaling factor. Before computing the angles, the input vector is standardized using z-score
    normalization. After computing the angles, each qubit undergoes an RY rotation followed by an RZ rotation using
    the same angle. Finally, a ladder-style entanglement is applied via CNOT gates linking adjacent qubits.

    The overall circuit is given by:

        |Φ(x)⟩ = U_ent ( ⊗_{i=1}^{n_qubits} RZ(φ_i) RY(φ_i) ) |0⟩^{⊗ n_qubits}

    where U_ent is the ladder entanglement operator implemented by sequential CNOT gates.
    """

    def __init__(self, n_qubits: int = 10, scaling: float = np.pi, weight_matrix: np.ndarray = None) -> None:
        """Initialize the Global Linear Projection with Uniform Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            scaling (float, optional): Fixed scaling factor (s) for computing rotation angles. Default is pi.
            weight_matrix (np.ndarray, optional): A fixed weight matrix of shape (n_qubits, 80) used to compute the
                                                  inner products with the input vector. If None, a default
                                                  weight matrix with values linearly spaced between -1 and 1 is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

        # Initialize the fixed weight matrix if not provided
        if weight_matrix is None:
            # Create a default weight matrix with values linearly spaced between -1 and 1
            self.weight_matrix: np.ndarray = np.linspace(-1, 1, n_qubits * 80).reshape(n_qubits, 80)
        else:
            if weight_matrix.shape != (n_qubits, 80):
                raise ValueError(f"weight_matrix must have shape (n_qubits, 80). Provided shape: {weight_matrix.shape}")
            self.weight_matrix: np.ndarray = weight_matrix

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map using global linear projection and uniform entanglement.

        Steps:
           1. Verify that the input vector has 80 elements.
           2. Apply z-score normalization to the input vector.
           3. For each qubit, compute the rotation angle φ_i as:
                      φ_i = scaling * (dot product of the i-th row of weight_matrix and normalized x).
           4. Apply an RY gate followed by an RZ gate with the computed angle on each qubit.
           5. Apply ladder-style entanglement via sequential CNOT gates linking adjacent qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Check input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 features, but got {x.shape[0]}.")

        # Apply z-score normalization to x
        mean_x: float = np.mean(x)
        std_x: float = np.std(x)
        if std_x < 1e-8:
            std_x = 1e-8  # Prevent division by zero
        x_norm: np.ndarray = (x - mean_x) / std_x

        # Compute rotation angles for each qubit using the fixed weight matrix
        # Each angle is computed as: φ_i = scaling * dot(weight_matrix[i], x_norm)
        angles: np.ndarray = self.scaling * np.dot(self.weight_matrix, x_norm)

        # Apply rotations for each qubit: first RY then RZ with the computed angle
        for i in range(self.n_qubits):
            qml.RY(phi=angles[i], wires=[i])
            qml.RZ(phi=angles[i], wires=[i])

        # Apply ladder-style entanglement using sequential CNOT gates
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
