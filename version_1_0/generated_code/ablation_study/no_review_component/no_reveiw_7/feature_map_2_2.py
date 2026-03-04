import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedLinearProjectionFeatureMap(BaseFeatureMap):
    """Enhanced Linear Projection with Multi-Axis Rotation Feature Map.

    This feature map encodes an 80-dimensional input (from PCA-reduced MNIST data) into
    a 10-qubit circuit. The circuit operates as follows:
      1. Each qubit is first initialized to an equal superposition state using a Hadamard gate.
      2. A fixed, non-trainable linear projection defined by a 10x80 matrix F^(1) computes a weighted
         sum of the input features for each qubit, and an RZ rotation with angle 2π*(F^(1)·x) is applied.
      3. An intermediate entanglement layer is applied using CZ gates arranged in a ring connectivity,
         establishing local correlations among qubits.
      4. A second fixed linear projection defined by a 10x80 matrix F^(2) computes another set of weighted
         sums for each qubit, and an RY rotation with angle 2π*(F^(2)·x) is applied, encoding complementary
         phase information.
      5. A final global entanglement layer is enacted via a fully-connected CZ configuration, entangling every
         pair of qubits to aggregate local and global features.

    Note: Although the conceptual design is independent of the number of qubits, this implementation
    is configured for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scale_factor: float = 2 * np.pi, seed: int = 42) -> None:
        """Initialize the Enhanced Linear Projection feature map.

        Args:
            n_qubits (int): Number of qubits. Must be 10 for this feature map.
            scale_factor (float, optional): Scaling factor for converting the linear projections to rotation angles.
                                              Defaults to 2π.
            seed (int, optional): Seed for reproducibility in generating fixed projection matrices. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale_factor: float = scale_factor

        if self.n_qubits != 10:
            raise ValueError("EnhancedLinearProjectionFeatureMap is designed for 10 qubits.")

        # Generate two fixed 10x80 projection matrices with normalized, orthogonal rows
        # We create 10 orthonormal vectors in R^80 by generating an 80x10 random matrix and performing QR decomposition.
        rng = np.random.default_rng(seed)

        # First projection matrix F^(1)
        A1 = rng.normal(size=(80, 10))
        Q1, _ = np.linalg.qr(A1)  # Q1 has shape (80, 10); its columns are orthonormal
        self.F1 = Q1.T           # Transpose to obtain a 10x80 matrix; each row is an orthonormal vector in R^80

        # Second projection matrix F^(2)
        A2 = rng.normal(size=(80, 10))
        Q2, _ = np.linalg.qr(A2)
        self.F2 = Q2.T           # 10x80 matrix with orthonormal rows

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The input 80-dimensional vector is encoded into the quantum circuit through two successive
        fixed linear projections and multi-axis rotations, interleaved with entanglement layers:
            1. Hadamard gates create an equal superposition on each of the 10 qubits.
            2. Each qubit undergoes an RZ rotation with angle 2π*(F^(1) · x).
            3. An intermediate entanglement layer is applied using CZ gates in a ring topology.
            4. Each qubit then undergoes an RY rotation with angle 2π*(F^(2) · x).
            5. A final fully-connected entanglement layer is applied using CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features (shape (80,)).")

        # Step 1: Initialize each qubit in an equal superposition state using Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 2: Apply the first linear projection followed by RZ rotations
        for qubit in range(self.n_qubits):
            # Compute rotation angle using F^(1) for the current qubit
            angle_rz: float = self.scale_factor * np.dot(self.F1[qubit, :], x)
            qml.RZ(phi=angle_rz, wires=[qubit])

        # Step 3: Intermediate entanglement layer using CZ gates in a ring topology
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits  # Ring: connects the last qubit to the first
            qml.CZ(wires=[qubit, next_qubit])

        # Step 4: Apply the second linear projection followed by RY rotations
        for qubit in range(self.n_qubits):
            # Compute rotation angle using F^(2) for the current qubit
            angle_ry: float = self.scale_factor * np.dot(self.F2[qubit, :], x)
            qml.RY(phi=angle_ry, wires=[qubit])

        # Step 5: Final global entanglement layer using a fully-connected CZ configuration
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
