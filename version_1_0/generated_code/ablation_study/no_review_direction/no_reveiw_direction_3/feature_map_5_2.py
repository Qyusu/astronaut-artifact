import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class InterleavedLocalGlobalCascadeWithExtraIPlus5Connectivity(BaseFeatureMap):
    """
    Interleaved Local-Global Cascade with Extra i+5 Connectivity feature map.
    
    This feature map encodes an 80-dimensional input by splitting it into 10 segments of 8 features,
    where each feature is normalized by a fixed constant C_{j,k} to ensure balanced rotation amplitudes.

    For each qubit j, the local encoding is divided into two blocks:
      - Block A (features 1–4): applies R_y followed by R_x rotations.
      - Block B (features 5–8): applies R_x followed by R_z rotations.

    These blocks are merged by a global encoding stage via R_y(π⟨w_j, x⟩) using Haar-derived projection vectors w_j.
    An extended entanglement network is then applied through layers of CZ gates with connectivity offsets
    1 (ring), 2 (skip), 3 (long-range), 4 (extended), and 5 (extra connectivity).
    Finally, a global R_z encoding using fixed Fourier projection vectors f_j is applied.

    Although the design in principle does not depend on the number of qubits, this implementation is
    intended to be executed on a 10-qubit simulator (i.e. an 80-dimensional input).
    """

    def __init__(self, n_qubits: int, local_dim: int = 8, norm_constants: np.ndarray = None, seed: int = 42) -> None:
        """Initialize the Interleaved Local-Global Cascade with Extra i+5 Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) with scaling constants C_{j,k}.
                If None, an array of ones is used.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For 10 qubits and 8 features each, total_dim = 80

        # Set normalization constants; if not provided, use ones
        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        self.seed: int = seed
        np.random.seed(self.seed)

        # Generate Haar-derived projection vectors w_j for the global R_y encoding stage.
        # Each w_j is a unit vector in R^(total_dim), obtained by normalizing a Gaussian random vector.
        self.w_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            vec = np.random.randn(self.total_dim)
            norm = np.linalg.norm(vec)
            self.w_vectors[j] = vec / norm if norm != 0 else vec

        # Generate Fourier projection vectors f_j for the final global R_z encoding stage.
        # Here, we use a cosine basis to form the projections and then normalize the vectors.
        self.f_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            vec = np.cos(2 * np.pi * (j + 1) * np.arange(self.total_dim) / self.total_dim)
            norm = np.linalg.norm(vec)
            self.f_vectors[j] = vec / norm if norm != 0 else vec

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Local-Global Cascade with Extra i+5 Connectivity.

        The input x is expected to be an array of shape (n_qubits * local_dim,).
        For 10 qubits and 8 features per qubit, x should be 80-dimensional.

        For each qubit j, the following operations are performed:
          1. Local encoding:
                Block A (features 1–4):
                     - R_y with angle π * C_{j,k} * x[8*j + k] for k = 0,1,2,3
                     - R_x with angle (π/3) * C_{j,k} * x[8*j + k] for k = 0,1,2,3
                Block B (features 5–8):
                     - R_x with angle (π/3) * C_{j,k} * x[8*j + k] for k = 4,5,6,7
                     - R_z with angle (π/2) * C_{j,k} * x[8*j + k] for k = 4,5,6,7
          2. Global merging via R_y with angle π * ⟨w_j, x⟩ using Haar-derived w_j.
          3. Extended entanglement network: Apply CZ gates connecting qubit j to qubits
             (j+1), (j+2), (j+3), (j+4), and (j+5) modulo n_qubits.
          4. Final global encoding: Apply R_z with angle π * ⟨f_j, x⟩ using Fourier projection f_j.
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Step 1: Local encoding on each qubit
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            # Block A: Process features 1-4 (indices 0-3)
            for k in range(0, 4):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply R_y rotation: angle = π * C_{j,k} * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Follow with R_x rotation: angle = (π/3) * C_{j,k} * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])

            # Block B: Process features 5-8 (indices 4-7)
            for k in range(4, 8):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply R_x rotation: angle = (π/3) * C_{j,k} * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Follow with R_z rotation: angle = (π/2) * C_{j,k} * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])

            # Step 2: Global merging via Haar-derived R_y rotation
            angle_w = np.pi * np.dot(self.w_vectors[j], x)
            qml.RY(phi=angle_w, wires=[j])

        # Step 3: Extended entanglement network
        # Apply CZ gates with connectivity offsets: 1 (ring), 2 (skip), 3 (long-range), 4 (extended), 5 (extra connectivity)
        for offset in [1, 2, 3, 4, 5]:
            for j in range(self.n_qubits):
                target = (j + offset) % self.n_qubits
                qml.CZ(wires=[j, target])

        # Step 4: Final global encoding via Fourier-based R_z rotations
        for j in range(self.n_qubits):
            angle_f = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_f, wires=[j])
