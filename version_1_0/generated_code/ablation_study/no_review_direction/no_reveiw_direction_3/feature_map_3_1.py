import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TripleEntangledDualCascadeFeatureMap(BaseFeatureMap):
    """
    Triple-Entangled Dual-Cascade Feature Map.

    This feature map partitions an 80-dimensional input (PCA-reduced MNIST data) into 10 groups (segments) of 8 features each.
    For each qubit j, every feature k in its segment is pre-scaled with a segment-specific normalization constant C_{j,k}.
    The local encoding on qubit j is performed via two sequential rotations on each feature:
      - R_y(π * C_{j,k} * x_{8(j-1)+k})
      - R_z((π/2) * C_{j,k} * x_{8(j-1)+k})
    Following the local encoding, an initial global rotation R_y(π * ⟨v_j, x⟩) is applied on each qubit using a fixed projection
    vector v_j, which is sampled via Haar-random sampling. This is intended to capture overall correlations in the data.

    The circuit then applies three entanglement layers:
      - Ring entanglement (U_ring): Applies CZ gates between adjacent qubits (qubit j and qubit (j+1) mod n_qubits).
      - Skip entanglement (U_skip): Applies CZ gates between qubits two apart (qubit j and qubit (j+2) mod n_qubits).
      - Long-range entanglement (U_long): Applies CZ gates between qubits three apart (qubit j and qubit (j+3) mod n_qubits).

    Finally, a secondary global encoding stage applies an R_x rotation with angle π * ⟨w_j, x⟩ on each qubit using another fixed
    Haar-random projection vector w_j. This completes the dual-cascade structure of the circuit.

    The overall circuit can be summarized as:
      Φ(x) = U_global2 · U_long · U_skip · U_ring [ ⨂_{j=1}^{10} ( ∏_{k=1}^{8} ( R_z((π/2)·C_{j,k}·x_{8(j-1)+k})  · R_y(π·C_{j,k}·x_{8(j-1)+k}) )  · R_y(π·⟨v_j, x⟩) ) ] |0⟩^⊗10,
    where U_global2 = ⨂_{j=1}^{10} R_x(π·⟨w_j, x⟩).
    """

    def __init__(self, n_qubits: int, local_dim: int = 8, 
                 norm_constants: np.ndarray = None, 
                 seed: int = 42) -> None:
        """Initialize the Triple-Entangled Dual-Cascade Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. With an 80-dimensional input and local_dim=8, this should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): A (n_qubits x local_dim) array of normalization constants C_{j,k}.
                These should be pre-computed from training statistics. If None, an array of ones is used.
            seed (int, optional): Seed for the Haar-random sampling of projection vectors. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        total_dim: int = self.n_qubits * self.local_dim
        
        # Set normalization constants; if not provided, default to ones
        if norm_constants is None:
            self.norm_constants: np.ndarray = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants
        
        # Initialize fixed projection vectors using Haar-random sampling
        rng = np.random.default_rng(seed)
        self.v_vectors: np.ndarray = np.zeros((n_qubits, total_dim))
        self.w_vectors: np.ndarray = np.zeros((n_qubits, total_dim))
        
        for j in range(n_qubits):
            # Haar-random unit vector for initial global rotation (v_j)
            v = rng.normal(size=total_dim)
            v /= np.linalg.norm(v)
            self.v_vectors[j] = v
            
            # Haar-random unit vector for secondary global rotation (w_j)
            w = rng.normal(size=total_dim)
            w /= np.linalg.norm(w)
            self.w_vectors[j] = w

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Triple-Entangled Dual-Cascade Feature Map.
        
        The 80-dimensional input x is partitioned into segments. For each qubit, local features are pre-scaled by
        their respective normalization constants and encoded via R_y and R_z rotations. An initial global R_y rotation
        is applied using a fixed projection vector v_j. The circuit then applies three entanglement layers (ring, skip, and
        long-range). Finally, a secondary global encoding is applied via an R_x rotation using another fixed projection
        vector w_j.
        
        Args:
            x (np.ndarray): Input data of shape (n_qubits*local_dim,), expected to be 80-dimensional.
        """
        total_dim: int = self.n_qubits * self.local_dim
        if x.shape[0] != total_dim:
            raise ValueError(f"Input x must have dimension {total_dim}, but got {x.shape[0]}")
        
        # Local encoding: apply feature-specific rotations on each qubit
        for j in range(self.n_qubits):
            for k in range(self.local_dim):
                idx: int = j * self.local_dim + k
                # Pre-scale the feature using the segment-specific normalization constant C_{j,k}
                scale: float = self.norm_constants[j, k]
                # Apply local rotations: first an R_y gate then an R_z gate
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                qml.RZ(phi=(np.pi/2) * scale * x[idx], wires=[j])
            
            # Apply the initial global rotation using projection vector v_j
            angle_v: float = np.pi * np.dot(self.v_vectors[j], x)
            qml.RY(phi=angle_v, wires=[j])
        
        # Entanglement Layers
        # Ring entanglement: connect adjacent qubits (j and j+1 modulo n_qubits)
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])
        
        # Skip entanglement: connect qubits two apart (j and j+2 modulo n_qubits)
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 2) % self.n_qubits])
        
        # Long-range entanglement: connect qubits three apart (j and j+3 modulo n_qubits)
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 3) % self.n_qubits])
        
        # Secondary global encoding stage: apply an R_x rotation using projection vector w_j
        for j in range(self.n_qubits):
            angle_w: float = np.pi * np.dot(self.w_vectors[j], x)
            qml.RX(phi=angle_w, wires=[j])
