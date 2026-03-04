import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class AdaptiveCompositeGlobalEncodingMapWithGranularNormalization(BaseFeatureMap):
    """
    Adaptive Composite Global Encoding Map with Granular Normalization feature map.

    This feature map encodes an 80-dimensional PCA-reduced input partitioned into 10 segments (one per qubit),
    each containing 8 features. Each feature is scaled by a constant C_{j,k} (provided via norm_constants),
    which should be computed using granular statistical measures (e.g., inverse standard deviation, MAD, robust z-score).

    For each qubit j, a local encoding is applied by sequentially applying rotations:
      - R_z with angle (π/2) * C_{j,k} * x
      - R_x with angle (π/3) * C_{j,k} * x
      - R_y with angle π * C_{j,k} * x
    for every feature k (1 to 8) in that qubit's segment.

    A composite global encoding is then implemented using a single R_y rotation on each qubit with an angle
    π ⟨g_j, x⟩, where the projection vector g_j is defined as:
         g_j = (w_v * v_j + w_h * h_j + w_f * f_j) / sqrt(w_v^2 + w_h^2 + w_f^2),
    and the vectors v_j, h_j, and f_j represent Haar, Hadamard, and Fourier projections respectively.

    Finally, a four-layer entanglement network is applied, using CZ gates in the following configurations:
      - U_ring:   entangles adjacent qubits (j and j+1)
      - U_skip:   entangles qubits two apart (j and j+2)
      - U_long:   entangles qubits three apart (j and j+3)
      - U_ext:    entangles qubits four apart (j and j+4)

    The overall operation is defined as:
      Φ(x) = [⊗₍ⱼ₌₁₎^₁₀ R_y(π ⟨g_j, x⟩)] · U_ext · U_long · U_skip · U_ring · [⊗₍ⱼ₌₁₎^₁₀ ∏₍ₖ₌₁₎⁸ (R_z(π/2 · C_{j,k} x) R_x(π/3 · C_{j,k} x) R_y(π · C_{j,k} x))] |0⟩^(⊗10).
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
        """Initialize the Adaptive Composite Global Encoding Map with Granular Normalization feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) for scaling features.
                If None, an array of ones is used.
            w_v (float, optional): Weight for the Haar projection. Defaults to 1.0.
            w_h (float, optional): Weight for the Hadamard projection. Defaults to 1.0.
            w_f (float, optional): Weight for the Fourier projection. Defaults to 1.0.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Haar projections.
                If None, they are generated as normalized random vectors.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Hadamard projections.
                If None, they are generated as alternating ±1 vectors and normalized.
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Fourier projections.
                If None, they are generated using cosine functions and normalized.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # e.g., 10 qubits * 8 features = 80

        np.random.seed(seed)
        self.seed: int = seed

        # Set normalization constants for local feature scaling
        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        # Prepare projection vectors for composite global encoding
        # v_vectors: Haar-inspired, use normalized random vectors if not provided
        if v_vectors is None:
            self.v_vectors = np.zeros((n_qubits, self.total_dim))
            for j in range(n_qubits):
                vec = np.random.randn(self.total_dim)
                norm = np.linalg.norm(vec)
                self.v_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if v_vectors.shape != (n_qubits, self.total_dim):
                raise ValueError(f"v_vectors must have shape ({n_qubits}, {self.total_dim})")
            self.v_vectors = v_vectors

        # h_vectors: Hadamard-inspired, use alternating ±1 if not provided
        if h_vectors is None:
            self.h_vectors = np.zeros((n_qubits, self.total_dim))
            for j in range(n_qubits):
                vec = np.array([1 if (i + j) % 2 == 0 else -1 for i in range(self.total_dim)], dtype=float)
                norm = np.linalg.norm(vec)
                self.h_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if h_vectors.shape != (n_qubits, self.total_dim):
                raise ValueError(f"h_vectors must have shape ({n_qubits}, {self.total_dim})")
            self.h_vectors = h_vectors

        # f_vectors: Fourier-inspired, generated using cosine functions if not provided
        if f_vectors is None:
            self.f_vectors = np.zeros((n_qubits, self.total_dim))
            for j in range(n_qubits):
                vec = np.cos(2 * np.pi * (np.arange(self.total_dim) + j) / self.total_dim)
                norm = np.linalg.norm(vec)
                self.f_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if f_vectors.shape != (n_qubits, self.total_dim):
                raise ValueError(f"f_vectors must have shape ({n_qubits}, {self.total_dim})")
            self.f_vectors = f_vectors

        # Store weights and compute normalization factor
        self.w_v: float = w_v
        self.w_h: float = w_h
        self.w_f: float = w_f
        self.weight_norm = np.sqrt(w_v**2 + w_h**2 + w_f**2)

        # Compute composite global projection vectors g_j for each qubit
        self.g_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            composite_vec = (self.w_v * self.v_vectors[j] + 
                             self.w_h * self.h_vectors[j] + 
                             self.w_f * self.f_vectors[j])
            self.g_vectors[j] = composite_vec / self.weight_norm

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Composite Global Encoding Map with Granular Normalization.

        The circuit applies the following sequence:
          1. Local encoding on each qubit:
             For each qubit j and each feature k in its 8-dimensional segment, sequentially apply:
               - R_z with angle (π/2) * C_{j,k} * x
               - R_x with angle (π/3) * C_{j,k} * x
               - R_y with angle π * C_{j,k} * x
          2. Four-layer entanglement network using CZ gates:
             - U_ring:   CZ between qubit j and (j+1) mod n_qubits
             - U_skip:   CZ between qubit j and (j+2) mod n_qubits
             - U_long:   CZ between qubit j and (j+3) mod n_qubits
             - U_ext:    CZ between qubit j and (j+4) mod n_qubits
          3. Composite global encoding on each qubit:
             For each qubit j, compute angle = π * ⟨g_j, x⟩ and apply a R_y rotation with this angle.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * local_dim,). For 10 qubits with 8 features per qubit,
                            the shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")
        
        # Step 1: Local encoding per qubit
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            for k in range(self.local_dim):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply R_z rotation: angle = (π/2) * C_{j,k} * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                # Apply R_x rotation: angle = (π/3) * C_{j,k} * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Apply R_y rotation: angle = π * C_{j,k} * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
        
        # Step 2: Four-layer entanglement network
        # U_ring: entangle adjacent qubits
        for j in range(self.n_qubits):
            target = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # U_skip: entangle qubits two apart
        for j in range(self.n_qubits):
            target = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # U_long: entangle qubits three apart
        for j in range(self.n_qubits):
            target = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # U_ext: entangle qubits four apart
        for j in range(self.n_qubits):
            target = (j + 4) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # Step 3: Composite global encoding
        for j in range(self.n_qubits):
            # Compute inner product between g_vector and input x
            angle = np.pi * np.dot(self.g_vectors[j], x)
            qml.RY(phi=angle, wires=[j])
