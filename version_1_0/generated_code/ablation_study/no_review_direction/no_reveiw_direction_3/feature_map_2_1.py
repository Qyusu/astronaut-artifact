import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HybridLocalGlobalExtendedEntanglementMap(BaseFeatureMap):
    """Hybrid Local-Global Extended Entanglement Feature Map.
    
    This feature map implements a hybrid local-global encoding strategy.
    The 80-dimensional input vector is divided into n_qubits equal segments
    (by default 10 qubits with 8 features per qubit). For each qubit, a series
    of local rotations (R_y, R_z, R_x in that order) are applied for each feature
    in its segment, capturing fine-grained local details. Then, a global R_y rotation
    is applied which uses a fixed projection vector (w_j) obtained from a deterministic
    orthonormalization (QR decomposition), integrating global correlations.
    Finally, two entanglement layers are added: a ring layer connecting adjacent qubits
    and a skip layer connecting qubits two apart. This construction aims to balance local
    detail with global structure in the QSVM kernel.
    """

    def __init__(self, n_qubits: int, local_dim: int = 8,
                 ry_factor: float = np.pi, rz_factor: float = np.pi/2,
                 rx_factor: float = np.pi/3, global_rotation_factor: float = np.pi,
                 seed: int = 42) -> None:
        """Initialize the Hybrid Local-Global Extended Entanglement Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input with local_dim=8, 
                            n_qubits should be 10.
            local_dim (int, optional): Number of features to encode per qubit. Defaults to 8.
            ry_factor (float, optional): Scaling factor for R_y rotations in local encoding. Defaults to np.pi.
            rz_factor (float, optional): Scaling factor for R_z rotations in local encoding. Defaults to np.pi/2.
            rx_factor (float, optional): Scaling factor for R_x rotations in local encoding. Defaults to np.pi/3.
            global_rotation_factor (float, optional): Scaling factor for the global R_y rotation. Defaults to np.pi.
            seed (int, optional): Seed for deterministic generation of the projection vectors. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.ry_factor: float = ry_factor
        self.rz_factor: float = rz_factor
        self.rx_factor: float = rx_factor
        self.global_rotation_factor: float = global_rotation_factor

        total_dim: int = self.n_qubits * self.local_dim  # Total input dimension, expected to be 80
        
        # Generate fixed, deterministic global projection vectors for each qubit.
        # Create a (total_dim, n_qubits) matrix with deterministic entries.
        # Though a random generator could be used with the seed, here we use a fixed arange for reproducibility.
        A: np.ndarray = np.arange(1, total_dim * self.n_qubits + 1, dtype=float).reshape(total_dim, self.n_qubits)
        
        # Perform QR decomposition to obtain an orthonormal basis in R^(total_dim).
        Q, _ = np.linalg.qr(A)
        # Q is of shape (total_dim, n_qubits). Each column Q[:,j] is an orthonormal vector.
        # Transpose to store as (n_qubits, total_dim) so that self.w_vectors[j] corresponds to qubit j.
        self.w_vectors: np.ndarray = Q.T

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hybrid Local-Global Extended Entanglement Feature Map.
        
        The 80-dimensional input x is divided into segments. On each qubit, local rotations are applied
        for each feature followed by a global rotation that encodes the complete input via a fixed projection.
        Finally, entanglement layers (ring and skip) are applied using controlled-Z (CZ) gates.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        total_dim: int = self.n_qubits * self.local_dim
        if x.shape[0] != total_dim:
            raise ValueError(f"Input x must have dimension {total_dim}, but got {x.shape[0]}")
        
        # Local encoding: For each qubit, process its corresponding segment of local_dim features.
        for j in range(self.n_qubits):
            for k in range(self.local_dim):
                idx: int = j * self.local_dim + k
                feature_val: float = x[idx]
                # Apply a sequence of rotations: R_y -> R_z -> R_x for each local feature
                qml.RY(phi=self.ry_factor * feature_val, wires=[j])
                qml.RZ(phi=self.rz_factor * feature_val, wires=[j])
                qml.RX(phi=self.rx_factor * feature_val, wires=[j])
            
            # Global encoding: Apply an extra R_y rotation on the qubit using the fixed projection vector w_j
            angle_global: float = self.global_rotation_factor * np.dot(self.w_vectors[j], x)
            qml.RY(phi=angle_global, wires=[j])
        
        # Entanglement Layers:
        # Ring entanglement: Connect each qubit with its neighbor (with wrap-around).
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])
        
        # Skip entanglement: Connect each qubit with the qubit two positions ahead (modulo n_qubits).
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 2) % self.n_qubits])
