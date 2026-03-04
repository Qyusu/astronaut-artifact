import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiAxisProjectionFeatureMap(BaseFeatureMap):
    """
    Multi-Axis Projection with Integrated Phase Kickback Feature Map.

    This circuit encodes an 80-dimensional input into a 10-qubit circuit using three fixed linear projections
    (F^(1), F^(2), F^(3)) that map the classical data into rotation angles for R_z, R_x, and R_y gates respectively.
    The circuit architecture is as follows:
      1. Apply a Hadamard layer to all qubits to generate a uniform superposition.
      2. Compute rotation angles for R_z gates using the first projection F^(1) and apply these rotations.
      3. Apply an intermediate entanglement layer U_CZ^(1) using CZ gates to disperse phase information.
      4. Compute rotation angles for R_x gates using the second projection F^(2) and apply these rotations.
      5. Apply a second entanglement layer U_CZ^(2) using CZ gates.
      6. Compute rotation angles for R_y gates using the third projection F^(3) and apply these rotations.
      7. Apply a final global entanglement layer U_CZ^(3) using CZ gates.

    The fixed projection matrices F^(1), F^(2), and F^(3) are generated as 10 x 80 orthonormal matrices, ensuring that the
    resulting rotation angles (after scaling by 2π) are optimally distributed in the [0, 2π] range. This design integrates
    phase kickback with multi-axis rotations to enhance the expressivity and robustness of the feature map.

    Note: Although the design is conceptually independent of the number of qubits, it is intended to be executed on a 10-qubit
    simulator (i.e., n_qubits must be 10) and the input vector must be of dimension 80.
    """

    def __init__(self, n_qubits: int, scale_factor: float = 2 * np.pi, seed: int = 0) -> None:
        """Initialize the Multi-Axis Projection feature map.

        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10 qubits.
            scale_factor (float, optional): Scaling factor to transform projected values to rotation angles. Defaults to 2π.
            seed (int, optional): Seed for reproducibility when generating fixed projection matrices. Defaults to 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale_factor: float = scale_factor
        self.seed: int = seed

        if self.n_qubits != 10:
            raise ValueError("MultiAxisProjectionFeatureMap is designed for 10 qubits.")

        # Set random seed for reproducibility
        rng = np.random.default_rng(self.seed)

        # Generate three fixed 10 x 80 projection matrices with orthonormal rows.
        # For each projection matrix, we generate a random matrix of shape (10, 80) and orthonormalize its rows.
        def generate_orthonormal_matrix(rows: int, cols: int) -> np.ndarray:
            # Generate a random matrix of shape (rows, cols)
            A = rng.standard_normal((rows, cols))
            # Orthonormalize the rows: perform QR factorization on the transpose and then transpose back
            Q, _ = np.linalg.qr(A.T)
            return Q.T

        self.F1: np.ndarray = generate_orthonormal_matrix(self.n_qubits, 80)
        self.F2: np.ndarray = generate_orthonormal_matrix(self.n_qubits, 80)
        self.F3: np.ndarray = generate_orthonormal_matrix(self.n_qubits, 80)

        # Define controlled-Z entanglement layers with fixed connectivity patterns
        # U_CZ^(1): Entanglement layer following the R_z rotations
        self.cz1 = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]

        # U_CZ^(2): Entanglement layer following the R_x rotations
        self.cz2 = [(0, 9), (1, 2), (3, 4), (5, 6), (7, 8)]

        # U_CZ^(3): Final global entanglement layer following the R_y rotations
        self.cz3 = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The circuit executes the following steps:
          1. Apply a Hadamard gate to each qubit to create a uniform superposition.
          2. Compute rotation angles for R_z gates using the projection F^(1) and apply these rotations.
          3. Apply the first CZ entanglement layer U_CZ^(1).
          4. Compute rotation angles for R_x gates using the projection F^(2) and apply these rotations.
          5. Apply the second CZ entanglement layer U_CZ^(2).
          6. Compute rotation angles for R_y gates using the projection F^(3) and apply these rotations.
          7. Apply the final CZ entanglement layer U_CZ^(3).

        Args:
            x (np.ndarray): Input data vector with 80 features (shape: (80,)).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features (shape (80,)).")

        # Step 1: Apply Hadamard to all qubits to initialize uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 2: R_z rotations using the first projection F^(1)
        for qubit in range(self.n_qubits):
            angle = self.scale_factor * np.dot(self.F1[qubit], x)
            qml.RZ(phi=angle, wires=[qubit])

        # Step 3: Apply the first entanglement layer U_CZ^(1) using CZ gates
        for pair in self.cz1:
            qml.CZ(wires=list(pair))

        # Step 4: R_x rotations using the second projection F^(2)
        for qubit in range(self.n_qubits):
            angle = self.scale_factor * np.dot(self.F2[qubit], x)
            qml.RX(phi=angle, wires=[qubit])

        # Step 5: Apply the second entanglement layer U_CZ^(2) using CZ gates
        for pair in self.cz2:
            qml.CZ(wires=list(pair))

        # Step 6: R_y rotations using the third projection F^(3)
        for qubit in range(self.n_qubits):
            angle = self.scale_factor * np.dot(self.F3[qubit], x)
            qml.RY(phi=angle, wires=[qubit])

        # Step 7: Apply the final global entanglement layer U_CZ^(3) using CZ gates
        for pair in self.cz3:
            qml.CZ(wires=list(pair))
