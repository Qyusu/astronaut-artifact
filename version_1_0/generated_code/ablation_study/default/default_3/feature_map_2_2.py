import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class EnhancedGlobalLocalOverlapMap(BaseFeatureMap):
    """Enhanced Global-Local Overlap Map with Extended Entanglement feature map.

    This feature map is designed to encode both the global structural patterns as well as fine-grained local details
    from an 80-dimensional input vector. The encoding proceeds in three stages:
      1. Global Encoding:
         Each qubit is subjected to a series of RX rotations. For every qubit j and for each index k (k = 1,...,8),
         a fixed, non-trainable, orthonormal projection vector v_{j,k} (derived from an 80-dimensional orthonormal
         basis) is used to compute the inner product with the full input x. The qubit is rotated about the x-axis
         with an angle given by π multiplied by the inner product, i.e., R_x(π ⟨v_{j,k}, x⟩).
      2. Local Encoding:
         The input is partitioned into 10 segments (with 8 features per qubit). For each segment corresponding to qubit j
         and each feature k in that segment, the gate sequence R_z followed by R_y is applied. The rotation angles
         are modulated by predetermined variance-based scaling factor s_{j,k} as follows:
           R_z( (π/2) * s_{j,k} * x_element ) and R_y( π * s_{j,k} * x_element ).
      3. Extended Entanglement (U'_ent):
         An entanglement layer is applied that not only implements a ring connectivity through nearest-neighbor
         controlled-Z (CZ) operations but also injects additional selective CZ gates connecting non-adjacent qubits
         (in this case, qubits that are half the total number apart).

    The overall feature map is expressed as:
      Φ(x) = U'_ent ( ⨂₍ⱼ₌₁₎¹⁰ ∏₍ₖ₌₁₎⁸ [ R_x(π ⟨v_{j,k}, x⟩) · R_z((π/2) s_{j,k} x_{8(j-1)+k}) · R_y(π s_{j,k} x_{8(j-1)+k}) ] ) |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42) -> None:
        """Initialize the Enhanced Global-Local Overlap Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10, matching the 10-qubit simulator.
            n_local (int): Number of local rotations per qubit (features per segment). Default is 8 (10*8 = 80 features).
            random_seed (int): Seed for reproducibility in generating fixed non-trainable parameters. Default is 42.
        """
        # Initialize the base feature map
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.random_seed: int = random_seed

        # Ensure the input dimension (80) is met
        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80 to match the input dimension.")

        # Scaling factors for the rotations
        self.global_scale: float = np.pi       # For RX rotations in global encoding
        self.local_rz_scale: float = np.pi / 2   # For RZ rotations in local encoding
        self.local_ry_scale: float = np.pi       # For RY rotations in local encoding

        # Generate fixed, non-trainable orthonormal projection vectors for global encoding.
        # We generate an 80x80 random matrix and perform QR factorization to obtain an orthonormal basis in R^80.
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, 80))
        q, _ = np.linalg.qr(random_matrix)
        # Each column of global_basis is an orthonormal vector. Partitioned into 10 sets of 8 vectors each.
        self.global_basis: np.ndarray = q  # Shape: (80, 80)

        # Define predetermined variance-based scaling factors s_{j,k} for the local encoding rotations.
        # For demonstration, we set these factors using linearly spaced values across the 8 features for each qubit.
        self.s: np.ndarray = np.tile(np.linspace(0.8, 1.2, self.n_local), (self.n_qubits, 1))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Global-Local Overlap Map with Extended Entanglement.

        The encoding process proceeds as follows:
          1. For each qubit j and for each local index k (from 0 to n_local-1):
             - A global RX rotation is applied using the fixed projection vector v (the (j*n_local + k)-th column
               of the global basis) with an angle π·⟨v, x⟩.
             - Followed by local encoding where the corresponding feature x_{j*n_local + k} is used to
               apply a RZ rotation with angle (π/2) * s_{j,k} * x_element and a RY rotation with angle π * s_{j,k} * x_element.
          2. Extended Entanglement:
             - A ring entanglement layer is applied using CZ gates between each qubit and its neighbor (cyclic).
             - Additional selective CZ gates are then applied between qubits separated by n_qubits/2 to enhance
               non-local correlations.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Apply global and local encoding for each qubit
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                index = j * self.n_local + k
                # Global encoding: RX rotation based on the inner product with the fixed projection vector
                v = self.global_basis[:, index]
                projection = float(np.dot(v, x))
                qml.RX(phi=self.global_scale * projection, wires=[j])

                # Local encoding: Encode the dedicated feature in the j-th segment
                feature_value = float(x[index])
                scale_factor = self.s[j, k]
                qml.RZ(phi=self.local_rz_scale * scale_factor * feature_value, wires=[j])
                qml.RY(phi=self.local_ry_scale * scale_factor * feature_value, wires=[j])

        # Extended Entanglement Layer
        # First, apply a ring entanglement layer with nearest-neighbor CZ gates (cyclic connectivity)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Then, add additional selective CZ gates connecting non-adjacent qubits (e.g., qubits separated by n_qubits/2)
        half = self.n_qubits // 2
        for i in range(half):
            qml.CZ(wires=[i, i + half])
