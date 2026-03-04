import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SparseEntanglementEulerMapWithMergedTwoStageGlobalEncoding(BaseFeatureMap):
    """
    Sparse Entanglement Euler Map with Merged Two-Stage Global Encoding.

    This feature map encodes an 80-dimensional PCA-reduced input (partitioned into 10 segments of 8 features each) by:
      1. Locally encoding each feature using a sequence of rotations (R_z, R_x, and R_y) scaled by precomputed
         constants C_{j,k} (supplied via norm_constants), thus forming an Euler-like encoding of the local data.
      2. Applying a first global encoding stage via a composite R_y rotation on each qubit with an angle given by
         π * ⟨(v_j + h_j)/√2, x⟩, merging Haar- and Hadamard-inspired projections.
      3. Introducing a three-layer, sparse entanglement network across qubits using controlled-Z (CZ) gates in a
         ring, skip, and long-range configuration.
      4. Applying a final global encoding stage via a R_z rotation on each qubit with an angle π * ⟨f_j, x⟩, 
         which incorporates a Fourier-inspired projection to capture frequency-based correlations.

    The overall circuit is constructed as:

      |ψ> = [ ⊗₍j₌₁₎^(n_qubits) R_z(π ⟨f_j, x⟩) ] · U_long · U_skip · U_ring ·
            [ ⊗₍j₌₁₎^(n_qubits) ( R_y(π ⟨ (v_j+h_j)/√2, x⟩ ) · ∏₍k₌₁₎^(local_dim) ( R_z((π/2) C_{j,k} x_{8(j-1)+k}) · R_x((π/3) C_{j,k} x_{8(j-1)+k}) · R_y(π C_{j,k} x_{8(j-1)+k}) ) ) ] |0>^(⊗ n_qubits).

    Note: Although the design is independent of the number of qubits, this implementation is intended for a 10-qubit simulator
          (i.e. n_qubits = 10 and local_dim = 8 for an 80-dimensional input).
    """

    def __init__(self, 
                 n_qubits: int, 
                 local_dim: int = 8, 
                 norm_constants: np.ndarray = None,
                 v_vectors: np.ndarray = None,
                 h_vectors: np.ndarray = None,
                 f_vectors: np.ndarray = None,
                 seed: int = 42) -> None:
        """Initialize the Sparse Entanglement Euler Map with Merged Two-Stage Global Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) for scaling local features.
                If None, an array of ones is used.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Haar-inspired projections.
                If None, normalized random vectors are generated.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Hadamard-inspired projections.
                If None, alternating ±1 vectors (normalized) are used.
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Fourier-inspired projections.
                If None, they are generated using cosine functions and normalized.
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

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sparse Entanglement Euler Map with Merged Two-Stage Global Encoding.
        
        The circuit applies the following sequence of operations:
          1. For each qubit j:
             a. Apply a series of local rotations for each of its 8 features:
                - R_z with angle (π/2) * C_{j,k} * x[8*j+k]
                - R_x with angle (π/3) * C_{j,k} * x[8*j+k]
                - R_y with angle π * C_{j,k} * x[8*j+k]
             b. Apply a first-stage global encoding via R_y with angle
                π * ⟨ (v_j + h_j)/√2, x ⟩, merging Haar and Hadamard projections.
          2. Apply a three-layer entanglement network across qubits using CZ gates:
             - U_ring:    CZ between qubit j and (j+1) mod n_qubits
             - U_skip:    CZ between qubit j and (j+2) mod n_qubits
             - U_long:    CZ between qubit j and (j+3) mod n_qubits
          3. Apply a final global encoding via R_z on each qubit with angle
             π * ⟨ f_j, x ⟩, incorporating Fourier-inspired projections.
        
        Args:
            x (np.ndarray): Input data array of shape (n_qubits * local_dim,). For 10 qubits with 8 features each,
                            the shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")
        
        # Step 1: Local encoding and first-stage global encoding
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            # Apply local Euler-like encoding for 8 features on qubit j
            for k in range(self.local_dim):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Local R_z rotation: angle = (π/2) * scale * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                # Local R_x rotation: angle = (π/3) * scale * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Local R_y rotation: angle = π * scale * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
            
            # First-stage global encoding: merge Haar and Hadamard projections
            merged_vector = (self.v_vectors[j] + self.h_vectors[j]) / np.sqrt(2.0)
            angle_global = np.pi * np.dot(merged_vector, x)
            qml.RY(phi=angle_global, wires=[j])
        
        # Step 2: Three-layer entanglement network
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
        
        # Step 3: Final global encoding using Fourier-inspired projections
        for j in range(self.n_qubits):
            angle_final = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_final, wires=[j])
