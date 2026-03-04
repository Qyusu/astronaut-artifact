import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ReducedDepthEntanglementMergedTwoStageGlobalEncodingMap(BaseFeatureMap):
    """
    Reduced Depth Entanglement with Merged Two-Stage Global Encoding Map.

    This feature map implements the following procedure for an 80-dimensional input x that is divided into 10 segments
    (each of 8 features):
      1. Local encoding: For each qubit j, its allocated 8 features are encoded using a fixed sequence of rotations:
         R_y, then R_x, then R_z with angles proportional to π, π/3, and π/2 respectively, each scaled by a
         refined constant C₍j,k₎ (which may be determined via z-score normalization and hardware error-characterization data).
      2. Entanglement network: Three layers are applied sequentially:
         - U_ring: CZ gates between adjacent qubits (qubit j and (j+1) mod n_qubits).
         - U_skip: CZ gates between qubits two apart (qubit j and (j+2) mod n_qubits).
         - U_long: CZ gates between qubits three apart (qubit j and (j+3) mod n_qubits).
      3. Optional three-qubit interaction layer (U_int): A fixed interaction layer is applied using Toffoli gates on disjoint
         groups of three qubits to capture higher-order correlations.
      4. Global encoding (merged two-stage):
         - First stage: An R_y rotation on each qubit with angle = π * <(v_j+h_j)/√2, x>, fusing Haar and Hadamard information.
         - Second stage: An R_z rotation on each qubit with angle = π * <f_j, x>, using Fourier projections to refine global
           state correlations.

    The overall circuit is given by:

      |ψ⟩ = [ ⨂₍j=1₎^(10) ( R_z(π ⟨f_j,x⟩)  R_y(π ⟨(v_j+h_j)/√2,x⟩) ) ] · U_int · U_long · U_skip · U_ring ·
            [ ⨂₍j=1₎^(10) ∏₍k=1₎^(8) ( R_z((π/2)*C₍j,k₎x_{8(j-1)+k})  R_x((π/3)*C₍j,k₎x_{8(j-1)+k})  R_y(π*C₍j,k₎x_{8(j-1)+k}) ) ] |0⟩^(⊗10).

    Note: The operator ordering is such that the local encoding is implemented first, followed by the entanglement
          layers, then the optional three-qubit interaction layer, and finally the global encoding rotations.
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
        Initialize the Reduced Depth Entanglement with Merged Two-Stage Global Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) containing scaling constants C₍j,k₎.
                If None, defaults to an array of ones.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Haar-inspired projections.
                If None, each row is generated as a normalized random vector.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Hadamard-inspired projections.
                If None, each row is generated as an alternating ±1 vector (normalized).
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Fourier-inspired projections.
                If None, each row is generated using cosine functions and normalized.
            use_int (bool, optional): Whether to include the fixed three-qubit interaction layer U_int. Defaults to True.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # e.g., 10 qubits * 8 features = 80
        self.use_int: bool = use_int
        self.seed: int = seed
        np.random.seed(self.seed)

        # Set normalization constants for local encoding
        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        # Global projection vectors have dimension equal to total_dim (80 in our case)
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
        """
        Construct the quantum circuit for the Reduced Depth Entanglement with Merged Two-Stage Global Encoding Map.
        
        The circuit applies the following operations on the input x (of shape (n_qubits * local_dim,), e.g., (80,)):
          1. Local encoding: For each qubit j and for each feature k in its allocated 8 features, apply rotations in the order:
             R_y (angle = π * C₍j,k₎ * x[index]), then R_x (angle = (π/3) * C₍j,k₎ * x[index]), then R_z (angle = (π/2) * C₍j,k₎ * x[index]).
          2. Entanglement network:
             - U_ring: CZ between qubit j and (j+1) mod n_qubits.
             - U_skip: CZ between qubit j and (j+2) mod n_qubits.
             - U_long: CZ between qubit j and (j+3) mod n_qubits.
          3. Optional three-qubit interaction layer U_int:
             For disjoint groups of three qubits (e.g., qubits [0,1,2], [3,4,5], [6,7,8]), apply a Toffoli gate.
          4. Global encoding (merged two-stage):
             For each qubit j:
               a. Compute composite vector = (v_j + h_j) / √2 and apply R_y with angle = π * ⟨composite, x⟩.
               b. Apply R_z with angle = π * ⟨f_j, x⟩.
        
        Args:
            x (np.ndarray): Input data array of shape (n_qubits * local_dim,). For 10 qubits with 8 features each, shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")
        
        # Step 1: Local encoding for each qubit
        # For each qubit, sequentially apply rotations for each of its 8 features.
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            for k in range(self.local_dim):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                # According to the design, the fixed sequence is: R_y, then R_x, then R_z.
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
        
        # Step 2: Entanglement network (three layers)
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
        
        # Step 3: Optional three-qubit interaction layer (U_int)
        if self.use_int:
            # Apply Toffoli gates on disjoint groups of three qubits
            for i in range(0, self.n_qubits - 2, 3):
                # Toffoli gate acts on three wires: first two as controls, last as target
                qml.Toffoli(wires=[i, i + 1, i + 2])
        
        # Step 4: Global encoding (merged two-stage)
        for j in range(self.n_qubits):
            # Stage 1: Composite R_y rotation based on (v_j + h_j)/sqrt(2)
            composite_vector = (self.v_vectors[j] + self.h_vectors[j]) / np.sqrt(2)
            angle_global_y = np.pi * np.dot(composite_vector, x)
            qml.RY(phi=angle_global_y, wires=[j])
            
            # Stage 2: R_z rotation based on Fourier projection f_j
            angle_global_z = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_global_z, wires=[j])
