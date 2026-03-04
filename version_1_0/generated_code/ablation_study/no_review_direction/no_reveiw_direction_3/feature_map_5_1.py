import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HaarFourierHybridCascadeMapWithExtendedIPlus5Entanglement(BaseFeatureMap):
    """
    Haar-Fourier Hybrid Cascade Map with Extended i+5 Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input by splitting the data into 10 groups of 8 features,
    corresponding to 10 qubits. Each feature is pre-scaled by a fixed normalization constant C_{j,k} to ensure stable
    rotation angles. For each qubit j, the encoding proceeds as follows:
      1. Local encoding: For each feature k (k = 1,...,8), apply sequential rotations on qubit j:
           - R_y with angle π * C_{j,k} * x[8*j + k]
           - R_x with angle (π/3) * C_{j,k} * x[8*j + k]
           - R_z with angle (π/2) * C_{j,k} * x[8*j + k]
         (Note: In code, indices are 0-indexed so k runs from 0 to 7.)
      2. First global encoding stage: Apply R_y with angle π * ⟨v_j, x⟩ using Haar-distributed projection vectors v_j.
      3. Second global encoding stage: Apply R_x with angle π * ⟨h_j, x⟩ using Hadamard basis projection vectors h_j.
      4. Entanglement network: Apply CZ gates connecting qubit j to qubits (j+1), (j+2), (j+3), (j+4), and (j+5) modulo 10
         (representing ring, skip, long-range, extended, and extra i+5 connections, respectively).
      5. Tertiary global encoding stage: Apply R_z with angle π * ⟨f_j, x⟩ using Fourier projection vectors f_j.

    All rotations are non-trainable and linearly depend on the input features, ensuring fixed, reproducible encoding.
    Although the design is in principle independent of the number of qubits, this implementation is intended for a
    10-qubit simulator (i.e., 80 input features).
    """
    def __init__(self, n_qubits: int, local_dim: int = 8, norm_constants: np.ndarray = None, seed: int = 42) -> None:
        """Initialize the Haar-Fourier Hybrid Cascade Map with Extended i+5 Entanglement.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) containing the fixed scaling
                constants C_{j,k}. If None, an array of ones is used.
            seed (int, optional): Seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For 10 qubits and 8 features per qubit, total_dim = 80

        # Set normalization constants; if not provided, default to ones
        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        self.seed: int = seed
        np.random.seed(self.seed)

        # Generate Haar-distributed projection vectors v_j for the first global encoding stage.
        # Each v_j is a unit vector in R^(total_dim), obtained by normalizing a Gaussian random vector.
        self.v_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            vec = np.random.randn(self.total_dim)
            norm = np.linalg.norm(vec)
            self.v_vectors[j] = vec / norm if norm != 0 else vec

        # Generate Hadamard basis projection vectors h_j for the second global encoding stage.
        # Here, we simulate Hadamard projections by generating random ±1 entries and normalizing.
        self.h_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            vec = np.random.choice([-1, 1], size=self.total_dim)
            norm = np.linalg.norm(vec)
            self.h_vectors[j] = vec / norm if norm != 0 else vec

        # Generate Fourier projection vectors f_j for the tertiary global encoding stage using a cosine basis.
        self.f_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            vec = np.cos(2 * np.pi * (j + 1) * np.arange(self.total_dim) / self.total_dim)
            norm = np.linalg.norm(vec)
            self.f_vectors[j] = vec / norm if norm != 0 else vec

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Haar-Fourier Hybrid Cascade Map with Extended i+5 Entanglement.

        The input x is expected to be an array of shape (n_qubits * local_dim,). For 10 qubits and 8 features per qubit,
        x should be 80-dimensional.

        For each qubit j, the following operations are applied:
          1. Local encoding: For each feature k (0 to 7), sequentially apply:
                - R_y with angle π * C_{j,k} * x[8*j + k]
                - R_x with angle (π/3) * C_{j,k} * x[8*j + k]
                - R_z with angle (π/2) * C_{j,k} * x[8*j + k]
          2. First global encoding stage: Apply R_y with angle π * ⟨v_j, x⟩ (Haar-based).
          3. Second global encoding stage: Apply R_x with angle π * ⟨h_j, x⟩ (Hadamard-based).
          4. Entanglement network: Apply CZ gates connecting qubit j to qubits (j+1), (j+2), (j+3), (j+4), and (j+5) modulo n_qubits.
          5. Tertiary global encoding stage: Apply R_z with angle π * ⟨f_j, x⟩ (Fourier-based) on each qubit.
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Step 1 & 2: Local encoding and first two global encodings on each qubit
        for j in range(self.n_qubits):
            # Local rotations: process each of the 8 features for qubit j
            for k in range(self.local_dim):
                idx = j * self.local_dim + k
                scale = self.norm_constants[j, k]
                # Apply local rotation: R_y with angle = π * C_{j,k} * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Inserted rotation: R_x with angle = (π/3) * C_{j,k} * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Final local rotation: R_z with angle = (π/2) * C_{j,k} * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
            
            # First global encoding: Haar-based R_y rotation using projection vector v_j
            angle_v = np.pi * np.dot(self.v_vectors[j], x)
            qml.RY(phi=angle_v, wires=[j])
            
            # Second global encoding: Hadamard-based R_x rotation using projection vector h_j
            angle_h = np.pi * np.dot(self.h_vectors[j], x)
            qml.RX(phi=angle_h, wires=[j])

        # Step 4: Entanglement network
        # Apply CZ gates with offsets 1 (ring), 2 (skip), 3 (long-range), 4 (extended), and 5 (extra long-range)
        for offset in [1, 2, 3, 4, 5]:
            for j in range(self.n_qubits):
                target = (j + offset) % self.n_qubits
                qml.CZ(wires=[j, target])

        # Step 5: Tertiary global encoding: Fourier-based R_z rotation on each qubit
        for j in range(self.n_qubits):
            angle_f = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_f, wires=[j])
