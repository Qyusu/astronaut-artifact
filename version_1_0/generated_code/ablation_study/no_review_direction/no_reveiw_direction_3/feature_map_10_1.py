import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class MultiBlockLocalEncodingWithEnhancedGlobalWeightingMap(BaseFeatureMap):
    """Multi-Block Local Encoding with Enhanced Global Weighting Map feature map.

    This feature map partitions an 80-dimensional input into 10 segments (8 features per qubit) and encodes each qubit’s
    features divided into three blocks:
      • Block A (features 1–3): Applies a sequence of R_z, then R_x, then R_y with angles scaled by (π/2, π/3, π) respectively.
      • Block B (features 4–6): Applies a sequence of R_x, then R_y, then R_z with angles scaled by (π/3, π, π/2) respectively.
      • Block C (features 7–8): Applies a sequence of R_y, then R_z, then R_x with angles scaled by (π, π/2, π/3) respectively.

    Following the local encoding, a streamlined entanglement network is applied using CZ gates in three layers:
      • U_ring: CZ between adjacent qubits.
      • U_skip: CZ between qubits two apart.
      • U_long: CZ between qubits three apart (indices modulo n_qubits).

    Global encoding is then performed by applying two rotations per qubit:
      • First, an R_y rotation with an angle proportional to the inner product with a composite projection vector g_j,
        where
            g_j = (w_v*v_j + w_h*h_j + w_f*f_j) / sqrt(w_v^2 + w_h^2 + w_f^2).
      • Second, an R_z rotation with an angle proportional to the inner product with a Fourier-inspired projection vector f_j.

    The overall circuit implements the unitary:
      Φ(x) = [⊗_j R_z(π⟨f_j, x⟩) R_y(π⟨g_j, x⟩)] · U_long · U_skip · U_ring · [⊗_j (local encoding)] |0⟩^(⊗ n_qubits).
    """

    def __init__(self,
                 n_qubits: int,
                 local_dim: int = 8,
                 norm_constants: np.ndarray = None,
                 w_v: float = 1.0,
                 w_h: float = 1.0,
                 w_f: float = 1.0,
                 v_vectors: np.ndarray = None,
                 h_vectors: np.ndarray = None,
                 f_vectors: np.ndarray = None,
                 seed: int = 42) -> None:
        """
        Initialize the Multi-Block Local Encoding with Enhanced Global Weighting Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) with scaling constants C_{j,k}.
                If None, defaults to ones.
            w_v (float, optional): Weight for the v projection vector in global encoding. Defaults to 1.0.
            w_h (float, optional): Weight for the h projection vector in global encoding. Defaults to 1.0.
            w_f (float, optional): Weight for the f projection vector in global encoding. Defaults to 1.0.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, total_dim) for projection vectors v_j.
                If None, random normalized vectors are generated.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, total_dim) for projection vectors h_j.
                If None, alternating sign vectors are generated and normalized.
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, total_dim) for Fourier-inspired projection vectors f_j.
                If None, vectors based on cosine functions are generated and normalized.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For 10 qubits and 8 features each, total_dim = 80
        self.w_v: float = w_v
        self.w_h: float = w_h
        self.w_f: float = w_f
        self.seed: int = seed
        np.random.seed(self.seed)

        # Set up normalization constants for local encoding
        if norm_constants is None:
            self.norm_constants = np.ones((self.n_qubits, self.local_dim))
        else:
            if norm_constants.shape != (self.n_qubits, self.local_dim):
                raise ValueError(f"norm_constants must have shape ({self.n_qubits}, {self.local_dim})")
            self.norm_constants = norm_constants

        # Set up global projection vectors if not provided
        if v_vectors is None:
            self.v_vectors = np.zeros((self.n_qubits, self.total_dim))
            for j in range(self.n_qubits):
                vec = np.random.randn(self.total_dim)
                norm = np.linalg.norm(vec)
                self.v_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if v_vectors.shape != (self.n_qubits, self.total_dim):
                raise ValueError(f"v_vectors must have shape ({self.n_qubits}, {self.total_dim})")
            self.v_vectors = v_vectors

        if h_vectors is None:
            self.h_vectors = np.zeros((self.n_qubits, self.total_dim))
            for j in range(self.n_qubits):
                vec = np.array([1 if (i + j) % 2 == 0 else -1 for i in range(self.total_dim)], dtype=float)
                norm = np.linalg.norm(vec)
                self.h_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if h_vectors.shape != (self.n_qubits, self.total_dim):
                raise ValueError(f"h_vectors must have shape ({self.n_qubits}, {self.total_dim})")
            self.h_vectors = h_vectors

        if f_vectors is None:
            self.f_vectors = np.zeros((self.n_qubits, self.total_dim))
            for j in range(self.n_qubits):
                vec = np.cos(2 * np.pi * (np.arange(self.total_dim) + j) / self.total_dim)
                norm = np.linalg.norm(vec)
                self.f_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if f_vectors.shape != (self.n_qubits, self.total_dim):
                raise ValueError(f"f_vectors must have shape ({self.n_qubits}, {self.total_dim})")
            self.f_vectors = f_vectors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Multi-Block Local Encoding with Enhanced Global Weighting Map.

        The circuit applies the following operations on the input x (of shape (n_qubits * local_dim,)):

        1. Local Encoding:
           For each qubit j, divide its 8 features into three blocks:
             • Block A (features indices 0–2):
                 - For each k in {0, 1, 2}:
                     * Apply R_z with angle = (π/2) * C_{j,k} * x[8*j + k]
                     * Apply R_x with angle = (π/3) * C_{j,k} * x[8*j + k]
                     * Apply R_y with angle = π * C_{j,k} * x[8*j + k]
             • Block B (features indices 3–5):
                 - For each k in {3, 4, 5}:
                     * Apply R_x with angle = (π/3) * C_{j,k} * x[8*j + k]
                     * Apply R_y with angle = π * C_{j,k} * x[8*j + k]
                     * Apply R_z with angle = (π/2) * C_{j,k} * x[8*j + k]
             • Block C (features indices 6–7):
                 - For each k in {6, 7}:
                     * Apply R_y with angle = π * C_{j,k} * x[8*j + k]
                     * Apply R_z with angle = (π/2) * C_{j,k} * x[8*j + k]
                     * Apply R_x with angle = (π/3) * C_{j,k} * x[8*j + k]

        2. Entanglement Network:
           Apply three layers of CZ gates:
             • U_ring: For each qubit j, apply CZ between qubit j and (j+1) mod n_qubits.
             • U_skip: For each qubit j, apply CZ between qubit j and (j+2) mod n_qubits.
             • U_long: For each qubit j, apply CZ between qubit j and (j+3) mod n_qubits.

        3. Global Encoding:
           For each qubit j:
             • Compute the composite projection vector
                   g_j = (w_v * v_j + w_h * h_j + w_f * f_j) / sqrt(w_v^2 + w_h^2 + w_f^2).
             • Apply R_y with angle = π * ⟨g_j, x⟩.
             • Apply R_z with angle = π * ⟨f_j, x⟩.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * local_dim,). For 10 qubits and 8 features each, x.shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Step 1: Local Encoding
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            # Block A: features indices 0, 1, 2
            for k in range(0, 3):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
            # Block B: features indices 3, 4, 5
            for k in range(3, 6):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
            # Block C: features indices 6, 7
            for k in range(6, 8):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])

        # Step 2: Entanglement Network
        # U_ring: CZ between adjacent qubits
        for j in range(self.n_qubits):
            target = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, target])
        # U_skip: CZ between qubits two apart
        for j in range(self.n_qubits):
            target = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, target])
        # U_long: CZ between qubits three apart
        for j in range(self.n_qubits):
            target = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, target])

        # Step 3: Global Encoding
        norm_factor = np.sqrt(self.w_v**2 + self.w_h**2 + self.w_f**2)
        for j in range(self.n_qubits):
            # Compute composite projection vector g_j
            composite_vector = (self.w_v * self.v_vectors[j] + self.w_h * self.h_vectors[j] + self.w_f * self.f_vectors[j]) / norm_factor
            angle_global_ry = np.pi * np.dot(composite_vector, x)
            qml.RY(phi=angle_global_ry, wires=[j])

            angle_global_rz = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_global_rz, wires=[j])
