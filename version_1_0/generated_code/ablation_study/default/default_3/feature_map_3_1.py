import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class CompositeGlobalLocalMap(BaseFeatureMap):
    """Composite Global-Local Map with Data-Driven Entanglement feature map.

    This feature map encodes an 80-dimensional input using a composite strategy that integrates
    global and local feature encodings followed by a data-driven entanglement layer.

    The encoding steps are as follows:
      1. Composite Global Encoding:
         For each qubit j, a composite value C_j is computed as a weighted sum of all 80 input features:
           C_j = \sum_{i=1}^{80} W_{ji} x_i,
         where the weights W_{ji} are fixed and derived from PCA explained variance.
         Each qubit is then rotated about the y-axis via R_y(π · C_j).

      2. Local Encoding:
         The input vector is partitioned into 10 segments (with 8 features per qubit).
         For each segment corresponding to qubit j and each feature k in that segment (index i = 8*j + k),
         local rotations are applied sequentially:
           R_z((π/2) · α_{j,k} · x_i) and then R_y(π · β_{j,k} · x_i),
         where α_{j,k} and β_{j,k} are predetermined scaling factors based on the PCA variance spectrum.

      3. Data-Driven Extended Entanglement (U_ent):
         An entanglement layer is constructed in two parts:
           a. A standard ring connectivity via controlled-Z (CZ) gates connecting each qubit with its
              nearest neighbor in a cyclic fashion.
           b. Additional selective CZ gates are applied between qubit pairs (j,l) if the covariance between
              their composite weight vectors exceeds a predetermined threshold γ. This covariance is computed
              from the fixed weight matrix W (each row corresponds to a qubit's weights) via PCA covariance analysis.

    The overall feature map is given by:
      Φ(x) = U_ent \Bigl( \bigotimes_{j=1}^{10} [ U_local^(j)(x) \; U_global^(j)(x) ] \Bigr)|0⟩^(⊗10),
    with
      U_global^(j)(x) = R_y(π \sum_{i=1}^{80} W_{ji} x_i),
      U_local^(j)(x) = \prod_{k=1}^{8} [ R_z((π/2) α_{j,k} x_{8j+k}) R_y(π β_{j,k} x_{8j+k}) ],
      and
      U_ent = CZ_{ring} \prod_{(j,l) \in P} CZ_{j,l}, \quad P = \{ (j,l) : Cov_{j,l} > γ \}.

    This design integrates holistic composite encoding, detailed local rotations, and data-driven entanglement to
    enhance quantum kernel performance without trainable parameters.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, gamma: float = 0.5) -> None:
        """Initialize the Composite Global-Local Map with Data-Driven Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (appropriate for a 10-qubit simulator).
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for generating fixed non-trainable parameters. Default is 42.
            gamma (float): Covariance threshold for selecting additional entanglement links. Default is 0.5.
        """
        # Initialize the base feature map
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.random_seed: int = random_seed
        self.gamma: float = gamma

        # Verify that the input dimension (80) is consistent
        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80 to match the input dimension.")

        # Generate the fixed weight matrix W of shape (n_qubits, 80) for composite global encoding.
        # These weights are derived (in practice) from the PCA explained variance and are non-trainable.
        rng = np.random.default_rng(self.random_seed)
        self.W: np.ndarray = rng.normal(size=(self.n_qubits, 80))

        # Compute the covariance matrix of the weight vectors (each row corresponds to a qubit's weights).
        # This covariance matrix (shape: n_qubits x n_qubits) is used for data-driven selective entanglement.
        self.cov_matrix: np.ndarray = np.cov(self.W, rowvar=True)

        # Define fixed variance-based scaling coefficients for the local encoding rotations.
        # α (for R_z) and β (for R_y) are set using linearly spaced values for demonstration purposes.
        self.alpha: np.ndarray = np.tile(np.linspace(0.8, 1.2, self.n_local), (self.n_qubits, 1))
        self.beta: np.ndarray = np.tile(np.linspace(1.2, 0.8, self.n_local), (self.n_qubits, 1))

        # Scaling factors for the rotation angles
        self.global_scale: float = np.pi       # For the composite global R_y rotation
        self.local_rz_scale: float = np.pi / 2   # For the local R_z rotations
        self.local_ry_scale: float = np.pi       # For the local R_y rotations

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Composite Global-Local Map with Data-Driven Entanglement.

        The encoding process comprises three stages:
          1. Composite Global Encoding: For each qubit j, compute the composite value C_j = \sum_{i=1}^{80} W_{ji} x_i
             and apply a global R_y rotation R_y(π \cdot C_j).
          2. Local Encoding: Partition the input x into 10 segments (8 features per qubit). For each qubit j and each
             local feature k, apply sequential rotations:
               R_z((π/2) · α_{j,k} · x_{8*j+k}) followed by R_y(π · β_{j,k} · x_{8*j+k}).
          3. Data-Driven Extended Entanglement:
             a. Apply standard ring entanglement via CZ gates connecting each qubit with its neighbor in a cyclic fashion.
             b. For each pair of non-adjacent qubits (j, l), if the covariance between their composite weight vectors
                exceeds the threshold γ, apply an additional CZ gate between qubits j and l.

        Args:
            x (np.ndarray): Input data as an 80-dimensional vector with shape (80,).
        """
        # Composite Global Encoding: Apply global R_y rotation based on composite value C_j for each qubit
        for j in range(self.n_qubits):
            # Compute composite value C_j = Σ_i W_{ji} * x_i
            composite = float(np.dot(self.W[j, :], x))
            qml.RY(phi=self.global_scale * composite, wires=[j])

        # Local Encoding: Process each qubit's dedicated segment of 8 features
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_value: float = float(x[idx])
                # Apply local R_z rotation
                qml.RZ(phi=self.local_rz_scale * self.alpha[j, k] * feature_value, wires=[j])
                # Apply local R_y rotation
                qml.RY(phi=self.local_ry_scale * self.beta[j, k] * feature_value, wires=[j])

        # Data-Driven Extended Entanglement Layer
        # 1. Ring entanglement: Apply CZ gates between each qubit and its nearest neighbor (cyclic connectivity)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # 2. Selective entanglement based on covariance analysis
        #    Apply additional CZ gates between non-adjacent qubits if their covariance exceeds gamma
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Skip if qubits j and l are adjacent in the ring (including cyclic connection)
                if l == (j + 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                if self.cov_matrix[j, l] > self.gamma:
                    qml.CZ(wires=[j, l])
