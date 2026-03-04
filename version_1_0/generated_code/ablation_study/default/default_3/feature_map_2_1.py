import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class HybridLocalGlobalRotationMap(BaseFeatureMap):
    """Hybrid Local-Global Rotation Map with Cross Entanglement feature map.

    This feature map partitions the 80-dimensional input into 10 segments of 8 features each, with each segment
    assigned to a dedicated qubit. For each qubit j:
      - Local encoding U_local^(j)(x):
          Applies, for k=1,...,8, a sequential pair of rotations:
            R_z( (pi/2) * alpha_{j,k} * x_{8*j+k} ) followed by R_y( pi * beta_{j,k} * x_{8*j+k} ),
          where alpha_{j,k} and beta_{j,k} are fixed, variance-based scaling coefficients.

      - Global encoding U_global^(j)(x):
          Applies, for l=1,...,8, an additional R_y rotation with angle computed as
            pi * ( <v_{j,l}, x> / ||x|| ),
          where {v_{j,l}} are fixed, predetermined orthonormal projection vectors spanning R^80.
          The normalization of the inner product ensures numerical stability.

      - Entanglement U_ext:
          First implements a standard ring entanglement layer via controlled-Z (CZ) gates connecting qubit j to
          qubit (j+1) mod 10, and then injects cross entanglement by applying CZ gates between pairs of non-adjacent
          qubits (specifically, qubits i and i+5 for i=0,...,4).

    The overall feature map is given by:
      Phi(x) = U_ext (  TensorProd_{j=1}^{10} [ U_global^(j)(x)  U_local^(j)(x) ]  ) |0>^(⊗10).
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, n_global: int = 8, random_seed: int = 42) -> None:
        """Initialize the Hybrid Local-Global Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (suitable for a 10-qubit simulator).
            n_local (int): Number of local rotations per qubit (features per segment). Default is 8 (10*8 = 80 features).
            n_global (int): Number of global rotations per qubit. Default is 8 (10*8 = 80 global projection vectors).
            random_seed (int): Seed for generating fixed non-trainable parameters. Default is 42.
        """
        # Initialize the base feature map
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.n_global: int = n_global
        self.random_seed: int = random_seed

        # Check that the total number of features matches the expected input dimension (80)
        if self.n_qubits * self.n_local != 80 or self.n_qubits * self.n_global != 80:
            raise ValueError("The product of n_qubits and n_local as well as n_qubits and n_global must equal 80.")

        # Define fixed variance-based scaling coefficients for local rotations
        # Here we define alpha (for R_z) and beta (for R_y) as 10x8 matrices with fixed values.
        # For demonstration, we use linearly spaced values across the 8 features for each qubit.
        self.alpha: np.ndarray = np.tile(np.linspace(0.8, 1.2, self.n_local), (self.n_qubits, 1))
        self.beta: np.ndarray = np.tile(np.linspace(1.2, 0.8, self.n_local), (self.n_qubits, 1))

        # Generate a fixed, non-trainable orthonormal basis for R^80 for the global rotations.
        # This basis is partitioned into 10 sets of 8 vectors each.
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, 80))
        q, _ = np.linalg.qr(random_matrix)
        self.global_basis: np.ndarray = q  # Each column is an orthonormal vector in R^80

        # Scaling factors for the rotation angles
        self.local_rz_scale: float = np.pi / 2  # for R_z in local encoding
        self.local_ry_scale: float = np.pi      # for R_y in local encoding
        self.global_scale: float = np.pi        # for R_y in global encoding

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Local-Global Rotation Map with Cross Entanglement.

        The input x (80-dimensional) is processed in two parts per qubit:
          1. Local encoding: Each qubit j receives its dedicated segment of 8 features. For each feature k,
             the circuit applies R_z( (pi/2) * alpha_{j,k} * x_element ) followed by R_y( pi * beta_{j,k} * x_element ).
          2. Global encoding: For each qubit j, 8 global R_y rotations are applied. The l-th rotation
             angle is computed as pi * ( <v, x> / ||x|| ), where v is the (j*n_global + l)-th column of the
             fixed global basis.
          3. Entanglement U_ext: A ring entanglement layer (using CZ gates between adjacent qubits in a cyclic
             manner) is applied, followed by cross entanglement in which CZ gates are applied between qubits
             i and i+n_qubits//2 to foster non-local correlations.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Local Encoding: Process each qubit's local segment
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_value: float = float(x[idx])
                # Apply R_z rotation with angle = (pi/2) * alpha * feature
                qml.RZ(phi=self.local_rz_scale * self.alpha[j, k] * feature_value, wires=[j])
                # Apply R_y rotation with angle = pi * beta * feature
                qml.RY(phi=self.local_ry_scale * self.beta[j, k] * feature_value, wires=[j])

        # Global Encoding: For each qubit, apply global R_y rotations based on the full input projection
        # Compute the norm of x for normalization to ensure numerical stability
        norm_x: float = np.linalg.norm(x) + 1e-8
        for j in range(self.n_qubits):
            for l in range(self.n_global):
                global_index: int = j * self.n_global + l
                # Retrieve the fixed orthonormal projection vector v for this rotation
                v: np.ndarray = self.global_basis[:, global_index]
                # Compute the normalized inner product <v, x> / ||x||
                projection: float = float(np.dot(v, x)) / norm_x
                # Apply R_y rotation with angle = pi * (normalized projection)
                qml.RY(phi=self.global_scale * projection, wires=[j])

        # Entanglement U_ext: First, apply a standard ring entanglement layer using CZ gates
        for j in range(self.n_qubits):
            next_qubit: int = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Then, inject cross entanglement by applying CZ gates between non-adjacent (opposite) qubits
        half: int = self.n_qubits // 2
        for i in range(half):
            qml.CZ(wires=[i, i + half])
