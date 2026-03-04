import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class GlobalOverlapRotationMap(BaseFeatureMap):
    """Global Overlap Rotation Map feature map.

    This feature map utilizes a fixed, non-trainable orthonormal basis for projecting the entire 80-dimensional
    input vector. The 80-dimensional orthonormal basis is partitioned into 10 sets of 8 vectors each, assigning one
    set per qubit. For the j-th qubit and its k-th rotation gate, the rotation angle is computed as:
        angle = π * ⟨ v_(j,k), x ⟩,
    where v_(j,k) is the fixed projection vector and x is the input data (assumed normalized).
    Following the RX rotations on each qubit, a ring entanglement layer is applied using controlled-Z gates
    connecting adjacent qubits in a cyclic manner.
    """

    def __init__(self, n_qubits: int = 10, n_rotations: int = 8, random_seed: int = 42) -> None:
        """Initialize the Global Overlap Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10 for the 10-qubit simulator.
            n_rotations (int): Number of RX rotation gates per qubit. Default is 8 (10 * 8 = 80 features).
            random_seed (int): Seed for the random number generator to create a fixed orthonormal basis. Default is 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_rotations: int = n_rotations
        self.random_seed: int = random_seed

        # Ensure that the product of n_qubits and n_rotations matches the input dimension (80)
        if self.n_qubits * self.n_rotations != 80:
            raise ValueError("The product of n_qubits and n_rotations must be 80 to match the input dimension.")

        # Initialize the fixed, non-trainable orthonormal basis for R^80
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, 80))
        q, _ = np.linalg.qr(random_matrix)
        # Each column of self.basis is an orthonormal vector forming the basis in R^80
        self.basis: np.ndarray = q  # Shape: (80, 80)

        # Scaling factor for the RX rotation angles
        self.rotation_scale: float = np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Global Overlap Rotation Map feature map.

        The 80-dimensional input x is projected onto fixed basis vectors. For each qubit j and for each of its
        associated RX rotation gates (indexed by k), the rotation angle is computed as:
            angle = π * ⟨ v_(j,k), x ⟩,
        where v_(j,k) is the (j * n_rotations + k)-th column of the orthonormal basis matrix.
        After processing all qubits with these RX rotations, a ring entanglement layer is applied using
        controlled-Z gates connecting each qubit to its neighbor in a cyclic pattern.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Apply RX rotations for each qubit based on projected overlaps with the basis vectors
        for qubit in range(self.n_qubits):
            for k in range(self.n_rotations):
                basis_index: int = qubit * self.n_rotations + k
                # Compute the projection <v, x>
                projection: float = float(np.dot(self.basis[:, basis_index], x))
                # Apply RX rotation with angle = π * projection
                qml.RX(phi=self.rotation_scale * projection, wires=[qubit])

        # Apply the ring entanglement layer using controlled-Z (CZ) gates in a cyclic manner
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
