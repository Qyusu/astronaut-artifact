import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class AlternatingBlockLocalRotationWithMergedGlobalEncodingAndTunedEntanglementMap(BaseFeatureMap):
    """
    Alternating Block Local Rotation with Merged Global Encoding and Tuned Entanglement Map feature map.

    This feature map encodes an 80-dimensional input (obtained via PCA reduction) partitioned into 10 segments
    (each of 8 features corresponding to one qubit) using the following operations:

    1. Local Encoding:
       Each qubit receives 8 features split into two blocks:
         • Block A (features 1–4):
             - Apply R_z with angle = (π/2) * C₍j,k₎ * x
             - Apply R_x with angle = (π/3) * C₍j,k₎ * x
             - Apply R_y with angle = π * C₍j,k₎ * x
         • Block B (features 5–8):
             - Apply R_y with angle = π * C₍j,k₎ * x
             - Apply R_x with angle = (π/3) * C₍j,k₎ * x
             - Apply R_z with angle = (π/2) * C₍j,k₎ * x

    2. Entanglement Network (Tuned):
       Three layers of CZ connections are applied:
         • U_ring: CZ between qubit j and (j+1) mod n_qubits
         • U_skip: CZ between qubit j and (j+2) mod n_qubits
         • U_long: CZ between qubit j and (j+3) mod n_qubits

    3. Optional Triple Interaction Layer (U_int):
       For each qubit j, a CCZ gate is applied on qubits [j, (j+1) mod n_qubits, (j+2) mod n_qubits] to capture higher-order correlations.
       The CCZ implementation uses a Hadamard on the target qubit, followed by a Toffoli gate, and another Hadamard.

    4. Merged Global Encoding:
       For each qubit j, two rotations are applied:
         • First, an R_y rotation with angle = π * ⟨(v_j + h_j)/√2, x⟩
         • Second, an R_z rotation with angle = π * ⟨f_j, x⟩
       Here, v_j and h_j are projection vectors used for complementary global feature extraction,
       and f_j is a Fourier-inspired projection vector.

    The overall unitary is constructed as:
      Global Encoding • U_int • U_long • U_skip • U_ring • Local Encoding
    which is applied to the initial state |0⟩^(⊗ n_qubits).
    """

    def __init__(self,
                 n_qubits: int,
                 local_dim: int = 8,
                 norm_constants: np.ndarray = None,
                 v_vectors: np.ndarray = None,
                 h_vectors: np.ndarray = None,
                 f_vectors: np.ndarray = None,
                 use_int: bool = True,
                 seed: int = 42) -> None:
        """
        Initialize the Alternating Block Local Rotation with Merged Global Encoding and Tuned Entanglement Map.

        Args:
            n_qubits (int): Number of qubits (for 80-dimensional input, n_qubits should be 10).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) with scaling constants C₍j,k₎.
                If None, defaults to ones.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for projection vectors v_j.
                If None, each vector is generated randomly and normalized.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for projection vectors h_j.
                If None, each vector is generated with an alternating ±1 pattern and normalized.
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Fourier-inspired projection vectors f_j.
                If None, each vector is generated using cosine functions and normalized.
            use_int (bool, optional): Whether to include the triple interaction layer U_int. Defaults to True.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For 10 qubits and 8 features each, total_dim = 80
        self.use_int: bool = use_int
        self.seed: int = seed
        np.random.seed(self.seed)

        # Set up normalization constants for local encoding
        if norm_constants is None:
            self.norm_constants = np.ones((self.n_qubits, self.local_dim))
        else:
            if norm_constants.shape != (self.n_qubits, self.local_dim):
                raise ValueError(f"norm_constants must have shape ({self.n_qubits}, {self.local_dim})")
            self.norm_constants = norm_constants

        # Set up global projection vectors
        # v_vectors: random normal vectors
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

        # h_vectors: alternating ±1 pattern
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

        # f_vectors: Fourier-inspired using cosine functions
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
        Construct the quantum circuit for the Alternating Block Local Rotation with Merged Global Encoding and Tuned Entanglement Map.
        
        The circuit applies the following operations on the input x (of shape (n_qubits * local_dim,), e.g., (80,)):

          1. Local Encoding:
             For each qubit j, the 8 features are divided into two blocks:
               • Block A (features 1–4):
                   For each k in 0 to 3:
                     - Apply R_z with angle = (π/2) * C₍j,k₎ * x[i]
                     - Apply R_x with angle = (π/3) * C₍j,k₎ * x[i]
                     - Apply R_y with angle = π * C₍j,k₎ * x[i]
               • Block B (features 5–8):
                   For each k in 4 to 7:
                     - Apply R_y with angle = π * C₍j,k₎ * x[i]
                     - Apply R_x with angle = (π/3) * C₍j,k₎ * x[i]
                     - Apply R_z with angle = (π/2) * C₍j,k₎ * x[i]

          2. Tuned Entanglement Network: 
             Apply CZ gates in three layers:
               - U_ring: CZ between qubit j and (j+1) mod n_qubits.
               - U_skip: CZ between qubit j and (j+2) mod n_qubits.
               - U_long: CZ between qubit j and (j+3) mod n_qubits.

          3. Optional Triple Interaction Layer (U_int):
             For each qubit j, apply a CCZ gate on qubits [j, (j+1) mod n_qubits, (j+2) mod n_qubits] to incorporate three-qubit interactions.
             The CCZ is implemented via a Hadamard on the target qubit, a Toffoli gate, then a Hadamard on the target.

          4. Merged Global Encoding:
             For each qubit j:
               - Compute the composite projection: (v_j + h_j)/√2.
               - Apply R_y with angle = π * ⟨(v_j + h_j)/√2, x⟩.
               - Apply R_z with angle = π * ⟨f_j, x⟩.

        The operations are applied sequentially to |0⟩^(⊗ n_qubits).
        
        Args:
            x (np.ndarray): Input data of shape (n_qubits * local_dim,). For 10 qubits and 8 features each, x.shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")
        
        # Step 1: Local Encoding
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            # Block A: features 1–4 (indices 0 to 3)
            for k in range(0, 4):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply rotations: R_z -> R_x -> R_y
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
            # Block B: features 5–8 (indices 4 to 7)
            for k in range(4, 8):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply rotations: R_y -> R_x -> R_z
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
        
        # Step 2: Tuned Entanglement Network
        # U_ring: Connect adjacent qubits
        for j in range(self.n_qubits):
            target = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # U_skip: Connect qubits two apart
        for j in range(self.n_qubits):
            target = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # U_long: Connect qubits three apart
        for j in range(self.n_qubits):
            target = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, target])
        
        # Step 3: Optional Triple Interaction Layer (U_int)
        if self.use_int:
            for j in range(self.n_qubits):
                wire0 = j
                wire1 = (j + 1) % self.n_qubits
                wire2 = (j + 2) % self.n_qubits  # target qubit for CCZ
                # Implement CCZ via Hadamard, Toffoli, then Hadamard
                qml.Hadamard(wires=[wire2])
                qml.Toffoli(wires=[wire0, wire1, wire2])
                qml.Hadamard(wires=[wire2])
        
        # Step 4: Merged Global Encoding
        for j in range(self.n_qubits):
            # Composite R_y rotation using (v_j + h_j)/√2
            composite_vector = (self.v_vectors[j] + self.h_vectors[j]) / np.sqrt(2)
            angle_global_y = np.pi * np.dot(composite_vector, x)
            qml.RY(phi=angle_global_y, wires=[j])
            
            # Global R_z rotation using Fourier-inspired f_j
            angle_global_z = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_global_z, wires=[j])
