import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class StreamlinedHybridCascadeMapWithMergedGlobalEncoding(BaseFeatureMap):
    """
    Streamlined Hybrid Cascade Map with Merged Global Encoding feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by dividing it into 10 segments of 8 features.
    Each feature is scaled by its fixed normalization constant C_{j,k} to stabilize rotation angles.
    For each qubit j, the local encoding is performed by sequentially applying an R_y gate with angle π·C_{j,k}·x
    followed by an R_x gate with angle (π/3)·C_{j,k}·x and an R_z gate with angle (π/2)·C_{j,k}·x for every feature k.
    A composite global encoding is then applied via a single R_y gate with angle π⟨g_j, x⟩, where
    g_j = (v_j + h_j)/√2, with v_j and h_j being fixed, Haar-derived and Hadamard-inspired projection vectors,
    respectively. Finally, a streamlined entanglement network is applied using CZ gates arranged with the
    following connectivity:
      - U_ring:   CZ between qubits j and j+1 (mod n_qubits)
      - U_skip:   CZ between qubits j and j+2 (mod n_qubits)
      - U_long:   CZ between qubits j and j+3 (mod n_qubits)
      - U_ext:    CZ between qubits j and j+4 (mod n_qubits)

    Although the design is general, this implementation is executed on a 10-qubit simulator (80-dimensional input).
    """

    def __init__(self, n_qubits: int, local_dim: int = 8, norm_constants: np.ndarray = None, seed: int = 42) -> None:
        """Initialize the Streamlined Hybrid Cascade Map with Merged Global Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) containing
                the normalization constants C_{j,k}. If None, an array of ones is used.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # e.g., 10 qubits * 8 features = 80

        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        self.seed: int = seed
        np.random.seed(self.seed)

        # Generate fixed projection vectors for the composite global encoding
        # For each qubit j, we generate two vectors:
        #  - v_j: Haar-derived projection vector (normalized Gaussian random vector)
        #  - h_j: Hadamard-inspired projection vector (random sign vector normalized)
        # The composite projection vector is defined as g_j = (v_j + h_j) / sqrt(2)

        self.v_vectors = np.zeros((n_qubits, self.total_dim))
        self.h_vectors = np.zeros((n_qubits, self.total_dim))

        for j in range(n_qubits):
            # Haar-derived vector v_j
            v = np.random.randn(self.total_dim)
            norm_v = np.linalg.norm(v)
            self.v_vectors[j] = v / norm_v if norm_v != 0 else v

            # Hadamard-inspired vector h_j: random ±1 entries
            h = np.random.choice([-1, 1], size=self.total_dim).astype(float)
            norm_h = np.linalg.norm(h)
            self.h_vectors[j] = h / norm_h if norm_h != 0 else h

        # Compute the composite projection vectors g_j for each qubit
        self.g_vectors = (self.v_vectors + self.h_vectors) / np.sqrt(2)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Hybrid Cascade Map with Merged Global Encoding.

        The input x is expected to be an array of shape (n_qubits * local_dim,).
        For 10 qubits and 8 features per qubit, x should be 80-dimensional.

        The circuit is constructed in the following sequence:
          1. Local encoding: For each qubit j and for every feature k, apply (in order) an R_y,
             an R_x, and an R_z rotation with angles scaled by π, π/3, and π/2 respectively.
          2. Entanglement network: Apply CZ gates with connectivity offsets:
             - U_ring:  between qubits j and j+1
             - U_skip:  between qubits j and j+2
             - U_long:  between qubits j and j+3
             - U_ext:   between qubits j and j+4
          3. Global composite encoding: For each qubit j, apply an R_y gate with angle π multiplyed by
             the inner product ⟨g_j, x⟩, where g_j is the composite projection vector (v_j + h_j)/√2.
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Step 1: Local encoding
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            for k in range(self.local_dim):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply R_y rotation: angle = π * C_{j,k} * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Follow with R_x rotation: angle = (π/3) * C_{j,k} * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Finally, apply R_z rotation: angle = (π/2) * C_{j,k} * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])

        # Step 2: Entanglement network
        # Define connectivity layers with offsets:
        # U_ring:   offset 1, U_skip: offset 2, U_long: offset 3, U_ext: offset 4
        for offset in [1, 2, 3, 4]:
            for j in range(self.n_qubits):
                target = (j + offset) % self.n_qubits
                qml.CZ(wires=[j, target])

        # Step 3: Composite global encoding
        # For each qubit j, apply an R_y gate with angle π * ⟨g_j, x⟩, where g_j = (v_j + h_j) / √2
        for j in range(self.n_qubits):
            angle = np.pi * np.dot(self.g_vectors[j], x)
            qml.RY(phi=angle, wires=[j])
