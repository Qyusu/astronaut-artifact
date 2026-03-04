import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LinearProjectionSingleAxisRotationGlobalCZEntanglementFeatureMap(BaseFeatureMap):
    """
    Linear Projection with Single-Axis Rotation and Global CZ Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by first computing a linear projection
    for each qubit using a fixed projection matrix F of dimensions (n_qubits x 80). For each qubit j,
    the rotation angle is computed as:

        θ_j = 2π * (∑[i=1 to 80] F_{ji} * x_i)

    A single RY rotation is then applied to each qubit with its corresponding angle. The circuit
    further incorporates entanglement in two layers:
      1. A local entanglement layer using a CNOT ladder that entangles adjacent qubits.
      2. A global entanglement layer using a cyclic pattern of CZ gates that couples pairs of qubits
         that are approximately half the system size apart, thereby linking distant qubit pairs.

    Overall, the circuit implements:

        Φ(x) = E_global ( ⨂[j=1 to n_qubits] RY(2π * ∑[i=1 to 80] F_{ji} * x_i) ) |0⟩^(⊗ n_qubits)

    where the global entanglement E_global is defined as the sequential application of a CNOT ladder
    (E_CNOT) followed by a cyclic CZ connection (E_CZ).
    
    Note:
      - The input x must be an 80-dimensional numpy array with values normalized to [0, 1].
      - The projection matrix is non-trainable and is either provided or generated randomly with
        nearly orthogonal rows.
    """

    def __init__(self, n_qubits: int = 10, projection_matrix: np.ndarray = None) -> None:
        """
        Initialize the Linear Projection with Single-Axis Rotation and Global CZ Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            projection_matrix (np.ndarray, optional): A fixed non-trainable projection matrix of shape
                (n_qubits x 80) used to compute the rotation angles. If None, a random matrix with
                nearly orthogonal rows is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # The input vector x is assumed to be 80-dimensional
        expected_shape = (self.n_qubits, 80)
        if projection_matrix is None:
            # Generate a random matrix and orthonormalize its rows
            temp = np.random.randn(80, self.n_qubits)  # Shape: (80, n_qubits)
            q, _ = np.linalg.qr(temp)  # q has shape: (80, n_qubits) with orthonormal columns
            # Transpose to get a matrix of shape (n_qubits, 80)
            self.projection_matrix: np.ndarray = q.T.copy()
        else:
            if projection_matrix.shape != expected_shape:
                raise ValueError(f"projection_matrix must have shape {expected_shape}, got {projection_matrix.shape}")
            self.projection_matrix: np.ndarray = projection_matrix

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Linear Projection with Single-Axis Rotation and Global CZ
        Entanglement feature map.

        The circuit performs the following operations:
          1. For each qubit j, computes a rotation angle using the linear projection:
                angle_j = 2π * (dot(F[j], x))
             and applies an RY rotation with that angle.
          2. Applies a local entanglement layer using a CNOT ladder that connects adjacent qubits.
          3. Applies a global entanglement layer using CZ gates in a cyclic pattern. For even n_qubits,
             this connects qubit j with qubit j + n_qubits//2 for j in [0, n_qubits//2).

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        # Step 1: Apply single-qubit RY rotations based on the linear projection
        for qubit in range(self.n_qubits):
            # Compute the rotation angle for qubit using the projection matrix F
            angle: float = 2 * np.pi * np.dot(self.projection_matrix[qubit], x)
            qml.RY(phi=angle, wires=[qubit])

        # Step 2: Apply the local entanglement layer using a CNOT ladder
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # Step 3: Apply the global entanglement layer using a cyclic pattern of CZ gates
        # For even n_qubits, connect qubit j with qubit j + n_qubits//2 for j in range(n_qubits//2)
        half: int = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
