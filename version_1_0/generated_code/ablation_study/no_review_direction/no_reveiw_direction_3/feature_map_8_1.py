import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OptimizedWeightedCompositeGlobalEncodingMap(BaseFeatureMap):
    """
    Optimized Weighted Composite Global Encoding Map.

    This feature map encodes an 80-dimensional PCA-reduced input (divided into 10 disjoint groups of 8 features each) by:
      1. Locally encoding each feature on every qubit using a sequence of rotations in the order R_y, R_z, and R_x with angles
         π, π/2, and π/3 respectively, each multiplied by a fixed normalization constant C₍j,k) derived from robust
         statistical measures.
      2. Applying a four-layer entanglement network using CZ gates in ring, skip, long-range, and extended configurations
         (with connectivity between qubit j and (j+1) mod n, (j+2) mod n, (j+3) mod n, and (j+4) mod n respectively).
      3. Performing a global encoding stage via a composite R_y rotation on each qubit with an angle computed as
         π times the inner product ⟨g_j, x⟩, where g_j is a weighted sum of Haar-, Hadamard-, and Fourier-inspired projection
         vectors, normalized by √(w_v² + w_h² + w_f²).

    The circuit is structured as follows (applied on the initial state |0⟩^(⊗n)):

      |ψ⟩ = [ ⨂₍j₌₁₎^(n_qubits) R_y(π ⟨g_j,x⟩) ] · U_ext · U_long · U_skip · U_ring ·
            [ ⨂₍j₌₁₎^(n_qubits) ∏₍k₌₁₎^(local_dim) ( R_x((π/3) C₍j,k₎ x_{8(j-1)+k})
                                                     R_z((π/2) C₍j,k₎ x_{8(j-1)+k})
                                                     R_y(π C₍j,k₎ x_{8(j-1)+k}) ) ] |0⟩^(⊗ n_qubits),

    where the entanglement layers are defined as:
      U_ring = ∏₍j₌₁₎^(n_qubits) CZ_{j,j+1},
      U_skip = ∏₍j₌₁₎^(n_qubits) CZ_{j,j+2},
      U_long = ∏₍j₌₁₎^(n_qubits) CZ_{j,j+3},
      U_ext  = ∏₍j₌₁₎^(n_qubits) CZ_{j,j+4},
    and
      g_j = (w_v * v_j + w_h * h_j + w_f * f_j) / sqrt(w_v² + w_h² + w_f²).

    Note: Although the design does not strictly depend on the number of qubits, this implementation is intended to be used
          on a 10-qubit simulator (with 80-dimensional input data).
    """

    def __init__(self,
                 n_qubits: int,
                 local_dim: int = 8,
                 norm_constants: np.ndarray = None,
                 v_vectors: np.ndarray = None,
                 h_vectors: np.ndarray = None,
                 f_vectors: np.ndarray = None,
                 w_v: float = 1.0,
                 w_h: float = 1.0,
                 w_f: float = 1.0,
                 seed: int = 42) -> None:
        """Initialize the Optimized Weighted Composite Global Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) for scaling local features.
                If None, an array of ones is used.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Haar-inspired projections.
                If None, normalized random vectors are generated.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Hadamard-inspired projections.
                If None, normalized alternating ±1 vectors are used.
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Fourier-inspired projections.
                If None, they are generated using cosine functions and normalized.
            w_v (float, optional): Weight for the Haar-inspired projection. Defaults to 1.0.
            w_h (float, optional): Weight for the Hadamard-inspired projection. Defaults to 1.0.
            w_f (float, optional): Weight for the Fourier-inspired projection. Defaults to 1.0.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # e.g., 10 qubits * 8 features = 80
        self.seed: int = seed
        np.random.seed(self.seed)

        # Set normalization constants for local feature scaling
        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        # Prepare Haar-inspired v_vectors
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

        # Prepare Hadamard-inspired h_vectors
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

        # Prepare Fourier-inspired f_vectors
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

        # Set fixed weights for the composite global encoding
        self.w_v: float = w_v
        self.w_h: float = w_h
        self.w_f: float = w_f
        self.weight_norm: float = np.sqrt(w_v**2 + w_h**2 + w_f**2) if (w_v or w_h or w_f) else 1.0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Weighted Composite Global Encoding Map.
        
        The circuit applies the following sequence of operations on an 80-dimensional input x:
          1. Local encoding on each qubit (each handling 8 features):
             For each feature k in qubit j, apply:
                - R_y with angle π * C₍j,k₎ * x[8*j + k]
                - R_z with angle (π/2) * C₍j,k₎ * x[8*j + k]
                - R_x with angle (π/3) * C₍j,k₎ * x[8*j + k]
          2. Four-layer entanglement network across qubits using CZ gates:
             - U_ring: entangle qubit j with (j+1) mod n_qubits
             - U_skip: entangle qubit j with (j+2) mod n_qubits
             - U_long: entangle qubit j with (j+3) mod n_qubits
             - U_ext:  entangle qubit j with (j+4) mod n_qubits
          3. Final global encoding via composite R_y rotations:
             For each qubit j, compute the weighted projection vector
               g_j = (w_v * v_j + w_h * h_j + w_f * f_j) / sqrt(w_v² + w_h² + w_f²),
             then apply R_y with angle π * ⟨g_j, x⟩.
        
        Args:
            x (np.ndarray): Input data array of shape (n_qubits * local_dim,). For 10 qubits with 8 features each,
                            the shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")
        
        # Step 1: Local encoding for each qubit
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            for k in range(self.local_dim):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply R_y rotation: angle = π * scale * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Apply R_z rotation: angle = (π/2) * scale * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                # Apply R_x rotation: angle = (π/3) * scale * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
        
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
        
        # Step 3: Final global composite encoding
        for j in range(self.n_qubits):
            # Compute the composite projection vector g_j
            g_j = (self.w_v * self.v_vectors[j] + self.w_h * self.h_vectors[j] + self.w_f * self.f_vectors[j]) / self.weight_norm
            angle = np.pi * np.dot(g_j, x)
            qml.RY(phi=angle, wires=[j])
