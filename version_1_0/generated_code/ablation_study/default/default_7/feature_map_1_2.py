import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HadamardEnhancedLinearProjectionMap(BaseFeatureMap):
    """
    Hadamard-Enhanced Linear Projection Map feature map.

    This feature map begins by applying a Hadamard gate to all qubits to prepare an even superposition state.
    Two independent predetermined projection matrices (F_y and F_z) of size (n_qubits, 80) are then used
    to compute rotation angles for RY and RZ gates respectively. For each qubit j, the rotation angles are
    computed as:

        angle_y[j] = alpha * (sum_{i=1}^{80} (F_y)_{ji} * x_i)
        angle_z[j] = alpha * (sum_{i=1}^{80} (F_z)_{ji} * x_i)

    A fixed scaling factor (alpha) is applied to these angles. Finally, a predetermined entangling
    layer employing Controlled-Z (CZ) gates arranged in a ring topology is applied to embed both local
    and non-local correlations.

    The overall circuit is given by:

        Φ(x) = E_CZ ( ⊗_{j=1}^{n_qubits} [ RY(angle_y[j]) RZ(angle_z[j]) ] ) H^(⊗ n_qubits) |0⟩^(⊗ n_qubits)

    where the input x is an 80-dimensional vector with each element normalized within [0.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, 
                 projection_matrix_y: np.ndarray = None, projection_matrix_z: np.ndarray = None) -> None:
        """
        Initialize the Hadamard-Enhanced Linear Projection Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            alpha (float, optional): Scaling factor for the computed rotation angles. Default is 1.0.
            projection_matrix_y (np.ndarray, optional): A predetermined (n_qubits x 80) matrix used for computing
                RY rotation angles. If None, a random orthonormal matrix is generated.
            projection_matrix_z (np.ndarray, optional): A predetermined (n_qubits x 80) matrix used for computing
                RZ rotation angles. If None, a random orthonormal matrix is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

        # The input vector x is assumed to be 80-dimensional
        expected_shape = (self.n_qubits, 80)

        # Generate or validate the projection matrix for RY rotations
        if projection_matrix_y is None:
            # Generate a random matrix and orthonormalize its rows
            temp_y = np.random.randn(80, self.n_qubits)  # Shape: (80, n_qubits)
            q_y, _ = np.linalg.qr(temp_y)  # q_y has shape: (80, n_qubits) with orthonormal columns
            self.projection_matrix_y: np.ndarray = q_y.T.copy()  # Shape: (n_qubits, 80)
        else:
            if projection_matrix_y.shape != expected_shape:
                raise ValueError(f"projection_matrix_y must have shape {expected_shape}, got {projection_matrix_y.shape}")
            self.projection_matrix_y: np.ndarray = projection_matrix_y

        # Generate or validate the projection matrix for RZ rotations
        if projection_matrix_z is None:
            temp_z = np.random.randn(80, self.n_qubits)  # Shape: (80, n_qubits)
            q_z, _ = np.linalg.qr(temp_z)  # q_z has shape: (80, n_qubits)
            self.projection_matrix_z: np.ndarray = q_z.T.copy()  # Shape: (n_qubits, 80)
        else:
            if projection_matrix_z.shape != expected_shape:
                raise ValueError(f"projection_matrix_z must have shape {expected_shape}, got {projection_matrix_z.shape}")
            self.projection_matrix_z: np.ndarray = projection_matrix_z

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hadamard-Enhanced Linear Projection Map.

        The circuit applies:
         1. A layer of Hadamard gates to all qubits to create an even superposition.
         2. For each qubit j, a RY and a RZ rotation with angles computed via a linear projection of the
            input vector x using the predetermined projection matrices.
         3. A final entangling layer using Controlled-Z (CZ) gates arranged in a ring topology.

        Args:
            x (np.ndarray): An 80-dimensional input vector where each element is normalized within [0.0, 1.0].
        """
        # Step 1: Apply Hadamard gates on all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 2: Compute and apply RY and RZ rotations based on linear projections of x
        for qubit in range(self.n_qubits):
            # Compute the rotation angles via dot products
            angle_y: float = self.alpha * np.dot(self.projection_matrix_y[qubit], x)
            angle_z: float = self.alpha * np.dot(self.projection_matrix_z[qubit], x)

            # Apply the rotations on the corresponding qubit
            qml.RY(phi=angle_y, wires=[qubit])
            qml.RZ(phi=angle_z, wires=[qubit])

        # Step 3: Apply the entangling layer using Controlled-Z (CZ) gates in a ring topology
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        # Complete the ring by entangling the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
