import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class InterleavedAlternatingLocalBlocksWithMergedGlobalEncoding(BaseFeatureMap):
    """
    Interleaved Alternating Local Blocks with Merged Global Encoding feature map.

    This feature map encodes an 80-dimensional input by partitioning it into 10 segments (one per qubit),
    each containing 8 features normalized by fixed constants C_{j,k}. For each qubit, the local encoding is
    done in two blocks:
      - Block A (features 1–4): Applied using the sequence R_y (π·C_{j,k}·x) then R_x ((π/3)·C_{j,k}·x)
        then R_z ((π/2)·C_{j,k}·x).
      - Block B (features 5–8): Applied using the sequence R_z ((π/2)·C_{j,k}·x) then R_x ((π/3)·C_{j,k}·x)
        then R_y (π·C_{j,k}·x).
    After the local encodings, a merged global encoding is performed via a tensor product of R_x rotations with
    angles π⟨f_j, x⟩, where f_j are fixed Fourier projection vectors. Finally, an entanglement network with
    three layers is applied:
      - U_ring:   CZ between adjacent qubits (offset 1)
      - U_skip:   CZ between qubits two apart (offset 2)
      - U_long:   CZ between qubits three apart (offset 3)
    This design ensures local information is first encoded, then globally integrated, and finally entangled 
    across all qubits, making it suitable for QSVM kernel applications on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, local_dim: int = 8, norm_constants: np.ndarray = None, seed: int = 42) -> None:
        """Initialize the Interleaved Alternating Local Blocks with Merged Global Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) containing the
                normalization constants C_{j,k}. If None, an array of ones is used.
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

        # Pre-compute fixed Fourier projection vectors f_j for global encoding.
        # Each f_j is a vector of length total_dim and is defined as a normalized cosine vector with a shift.
        self.f_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            # Create a Fourier-inspired projection vector using cosine components
            f_vec = np.cos(2 * np.pi * (np.arange(self.total_dim) + j) / self.total_dim)
            norm_f = np.linalg.norm(f_vec)
            if norm_f != 0:
                self.f_vectors[j] = f_vec / norm_f
            else:
                self.f_vectors[j] = f_vec

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Alternating Local Blocks with Merged Global Encoding.

        The circuit applies the following sequence:
          1. Local encoding on each qubit:
             - For Block A (features 1–4): apply R_y (π·C_{j,k}·x), then R_x ((π/3)·C_{j,k}·x), then R_z ((π/2)·C_{j,k}·x).
             - For Block B (features 5–8): apply R_z ((π/2)·C_{j,k}·x), then R_x ((π/3)·C_{j,k}·x), then R_y (π·C_{j,k}·x).
          2. Merged global encoding: apply a tensor product of R_x rotations with angle π⟨f_j, x⟩ on each qubit.
          3. Entanglement network:
             - U_ring: CZ between qubits j and j+1 (mod n_qubits)
             - U_skip: CZ between qubits j and j+2 (mod n_qubits)
             - U_long: CZ between qubits j and j+3 (mod n_qubits)

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * local_dim,). For 10 qubits and 8 features per qubit,
                the shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Step 1: Local encoding
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            # Block A: features 1-4
            for k in range(0, 4):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply R_y rotation: angle = π * C_{j,k} * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Follow with R_x rotation: angle = (π/3) * C_{j,k} * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Then apply R_z rotation: angle = (π/2) * C_{j,k} * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
            
            # Block B: features 5-8
            for k in range(4, 8):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply R_z rotation first: angle = (π/2) * C_{j,k} * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                # Follow with R_x rotation: angle = (π/3) * C_{j,k} * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Then apply R_y rotation: angle = π * C_{j,k} * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
        
        # Step 2: Merged global encoding using R_x rotations on each qubit
        for j in range(self.n_qubits):
            # Compute the angle as π times the inner product of the Fourier projection vector with the input x
            angle = np.pi * np.dot(self.f_vectors[j], x)
            qml.RX(phi=angle, wires=[j])
        
        # Step 3: Entanglement network
        # Apply three layers of CZ gates:
        # U_ring: adjacent qubits (offset 1)
        for j in range(self.n_qubits):
            target = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # U_skip: qubits two apart (offset 2)
        for j in range(self.n_qubits):
            target = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # U_long: qubits three apart (offset 3)
        for j in range(self.n_qubits):
            target = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, target])
