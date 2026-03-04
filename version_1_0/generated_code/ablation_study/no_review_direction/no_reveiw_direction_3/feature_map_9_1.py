import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EigentaskOptimizedGlobalAndTripleInteractionMap(BaseFeatureMap):
    """
    Eigentask-Optimized Global and Triple Interaction Map feature map.

    This feature map encodes an 80-dimensional input (obtained via PCA reduction) partitioned into 10 groups
    (each of 8 features corresponding to one qubit) using the following steps:

      1. Local Encoding:
         For each qubit j and its 8 allocated features (indexed by k), apply a fixed sequence of rotations:
           - R_y with angle = π * C₍j,k₎ * x
           - R_x with angle = (π/3) * C₍j,k₎ * x
           - R_z with angle = (π/2) * C₍j,k₎ * x
         where C₍j,k₎ are refined scaling constants obtained from granular z-score statistics and hardware error calibration.

      2. Entanglement Network:
         Three layers of CZ gates are applied:
           - U_ring: connects adjacent qubits (qubit j and (j+1) mod n_qubits)
           - U_skip: connects qubits two apart (qubit j and (j+2) mod n_qubits)
           - U_long: connects qubits three apart (qubit j and (j+3) mod n_qubits)

      3. Optional Triple Interaction Layer (U_int):
         For each qubit j, a CCZ gate is implemented on qubits [j, (j+1) mod n_qubits, (j+2) mod n_qubits] to capture higher-order correlations.
         The CCZ gate is constructed via a Hadamard, Toffoli, and another Hadamard on the target qubit.

      4. Global Encoding:
         A composite global encoding is applied on each qubit j in two stages:
           a. An R_y rotation with angle = π * <g_j, x>, where
              g_j = (w_v * v_j + w_h * h_j + w_f * f_j) / sqrt(w_v^2 + w_h^2 + w_f^2)
           b. An R_z rotation with angle = π * <f_j, x>
         Here, v_j, h_j, and f_j are projection vectors (Haar-inspired, Hadamard-inspired, and Fourier-inspired respectively).

    The overall circuit implements the operator ordering (read from right to left):
      Global Encoding • U_int • U_long • U_skip • U_ring • Local Encoding
    """

    def __init__(self,
                 n_qubits: int,
                 local_dim: int = 8,
                 norm_constants: np.ndarray = None,
                 v_vectors: np.ndarray = None,
                 h_vectors: np.ndarray = None,
                 f_vectors: np.ndarray = None,
                 use_int: bool = True,
                 w_v: float = 1.0,
                 w_h: float = 1.0,
                 w_f: float = 1.0,
                 seed: int = 42) -> None:
        """
        Initialize the Eigentask-Optimized Global and Triple Interaction Map feature map.

        Args:
            n_qubits (int): Number of qubits (for 80-dimensional input, n_qubits=10).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) with scaling constants C₍j,k₎.
                If None, defaults to ones.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Haar-inspired projections.
                If None, each vector is generated randomly and normalized.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Hadamard-inspired projections.
                If None, each vector is generated as an alternating ±1 vector and normalized.
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Fourier-inspired projections.
                If None, each vector is generated using cosine functions and normalized.
            use_int (bool, optional): Whether to include the triple interaction layer U_int. Defaults to True.
            w_v (float, optional): Weight for the v_vectors in global encoding. Defaults to 1.0.
            w_h (float, optional): Weight for the h_vectors in global encoding. Defaults to 1.0.
            w_f (float, optional): Weight for the f_vectors in global encoding. Defaults to 1.0.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For 10 qubits and 8 features each, total_dim = 80
        self.use_int: bool = use_int
        self.w_v: float = w_v
        self.w_h: float = w_h
        self.w_f: float = w_f
        self.weight_norm: float = np.sqrt(w_v**2 + w_h**2 + w_f**2)  # Normalization factor for composite global encoding
        self.seed: int = seed
        np.random.seed(self.seed)

        # Set up normalization constants for local encoding
        if norm_constants is None:
            self.norm_constants = np.ones((self.n_qubits, self.local_dim))
        else:
            if norm_constants.shape != (self.n_qubits, self.local_dim):
                raise ValueError(f"norm_constants must have shape ({self.n_qubits}, {self.local_dim})")
            self.norm_constants = norm_constants

        # Global projection vectors: dimension = total_dim (e.g. 80)
        # Haar-inspired v_vectors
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

        # Hadamard-inspired h_vectors
        if h_vectors is None:
            self.h_vectors = np.zeros((self.n_qubits, self.total_dim))
            for j in range(self.n_qubits):
                # Create an alternating pattern of 1 and -1
                vec = np.array([1 if (i + j) % 2 == 0 else -1 for i in range(self.total_dim)], dtype=float)
                norm = np.linalg.norm(vec)
                self.h_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if h_vectors.shape != (self.n_qubits, self.total_dim):
                raise ValueError(f"h_vectors must have shape ({self.n_qubits}, {self.total_dim})")
            self.h_vectors = h_vectors

        # Fourier-inspired f_vectors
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
        Construct the quantum circuit for the Eigentask-Optimized Global and Triple Interaction Map.
        
        The circuit applies the following operations on the input x (of shape (n_qubits * local_dim,), e.g., (80,)):
          1. Local encoding: For each qubit j and for each feature k in its allocated segment, apply rotations in the order:
             R_y (π * C₍j,k₎ * x), R_x ((π/3) * C₍j,k₎ * x), R_z ((π/2) * C₍j,k₎ * x).
          2. Entanglement network:
             - U_ring: CZ between qubit j and (j+1) mod n_qubits.
             - U_skip: CZ between qubit j and (j+2) mod n_qubits.
             - U_long: CZ between qubit j and (j+3) mod n_qubits.
          3. Optional triple interaction layer (U_int):
             For each qubit j, apply a CCZ gate on qubits [j, (j+1) mod n_qubits, (j+2) mod n_qubits].
             The CCZ is implemented via a Hadamard on the target, a Toffoli gate, followed by another Hadamard.
          4. Global encoding (merged two-stage):
             For each qubit j:
               a. Compute the composite projection vector g_j = (w_v*v_j + w_h*h_j + w_f*f_j) / sqrt(w_v^2 + w_h^2 + w_f^2),
                  then apply R_y with angle = π * <g_j, x>.
               b. Apply R_z with angle = π * <f_j, x>.
        
        Args:
            x (np.ndarray): Input data of shape (n_qubits * local_dim,). For 10 qubits and 8 features each, shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")
        
        # Step 1: Local Encoding
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            for k in range(self.local_dim):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # Apply rotations in the order: R_y, then R_x, then R_z
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])

        # Step 2: Entanglement Network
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
        
        # Step 3: Optional Triple Interaction Layer (U_int) using CCZ gates
        if self.use_int:
            for j in range(self.n_qubits):
                # Define the qubits for the CCZ gate with modulo arithmetic
                wire0 = j
                wire1 = (j + 1) % self.n_qubits
                wire2 = (j + 2) % self.n_qubits
                # Implement CCZ as: H on target, Toffoli, then H on target
                qml.Hadamard(wires=[wire2])
                qml.Toffoli(wires=[wire0, wire1, wire2])
                qml.Hadamard(wires=[wire2])
        
        # Step 4: Global Encoding (Merged Two-Stage)
        for j in range(self.n_qubits):
            # Stage 1: Composite R_y rotation using g_j = (w_v*v_j + w_h*h_j + w_f*f_j) / norm
            composite_vector = (self.w_v * self.v_vectors[j] + self.w_h * self.h_vectors[j] + self.w_f * self.f_vectors[j]) / self.weight_norm
            angle_global_y = np.pi * np.dot(composite_vector, x)
            qml.RY(phi=angle_global_y, wires=[j])
            
            # Stage 2: Global R_z rotation using Fourier projection f_j
            angle_global_z = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_global_z, wires=[j])
