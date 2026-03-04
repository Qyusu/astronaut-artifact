import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CascadeOverlapWithSkipEntanglementMapNormalizedProjectionVariant(BaseFeatureMap):
    """
    Cascade Overlap with Skip Entanglement Map (Normalized Projection Variant).

    This feature map partitions the 80-dimensional input into 10 groups of 8 features. For each qubit, local information 
    is encoded by sequentially applying an R_y gate followed by an R_z gate on each feature within the segment. Optionally, 
    a pre-normalization step can be applied (using fixed statistics) to each segment.

    In the cascading stage, each qubit further undergoes an R_x gate and an additional R_y gate, where the rotation 
    angles are determined by the inner products of the full input with fixed projection vectors (u_j and v_j), which 
    are unit vectors. These angles are scaled by a fixed normalization constant C to ensure that the angles remain in a 
    controlled range.

    Finally, two entanglement layers are applied. A ring entanglement layer applies CZ gates between adjacent qubits (with wrap-
    around) and a skip entanglement layer applies CZ gates between qubits separated by one qubit (i.e. between qubit i 
    and i+2 modulo 10), fusing local and global features.

    The overall circuit implements the transformation:
        Phi(x) = U_skip * U_ring [  tensor_product_{j=1}^{10} ( (prod_{k=1}^{8} (R_y(pi*x_{8(j-1)+k}) R_z((pi/2)*x_{8(j-1)+k}))
                    R_x( (pi*<u_j,x>)/C ) R_y( (pi*<v_j,x>)/C ) ) ] |0>^{\otimes 10}
    """

    def __init__(self, n_qubits: int, local_dim: int = 8,
                 ry_factor: float = np.pi, rz_factor: float = np.pi/2,
                 rx_proj_factor: float = np.pi, ry_proj_factor: float = np.pi,
                 norm_const: float = 1.0,
                 pre_normalize: bool = False,
                 norm_means: np.ndarray = None, norm_stds: np.ndarray = None,
                 seed: int = 42) -> None:
        """Initialize the Cascade Overlap with Skip Entanglement Map (Normalized Projection Variant).
        
        Args:
            n_qubits (int): Number of qubits. With an 80-dimensional input and local_dim=8, this should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            ry_factor (float, optional): Scaling factor for the local R_y rotations. Defaults to np.pi.
            rz_factor (float, optional): Scaling factor for the local R_z rotations. Defaults to np.pi/2.
            rx_proj_factor (float, optional): Scaling factor for the R_x projection rotation. Defaults to np.pi.
            ry_proj_factor (float, optional): Scaling factor for the R_y projection rotation. Defaults to np.pi.
            norm_const (float, optional): Normalization constant C for the projection inner products. Defaults to 1.0.
            pre_normalize (bool, optional): If True, apply pre-normalization to each local segment using provided statistics. Defaults to False.
            norm_means (np.ndarray, optional): Array of means for pre-normalization (shape must equal n_qubits*local_dim). Defaults to None.
            norm_stds (np.ndarray, optional): Array of standard deviations for pre-normalization (shape must equal n_qubits*local_dim). Defaults to None.
            seed (int, optional): Seed for deterministic generation of the projection vectors. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.ry_factor: float = ry_factor
        self.rz_factor: float = rz_factor
        self.rx_proj_factor: float = rx_proj_factor
        self.ry_proj_factor: float = ry_proj_factor
        self.norm_const: float = norm_const
        self.pre_normalize: bool = pre_normalize
        
        total_dim: int = self.n_qubits * self.local_dim  # Expected to be 80

        if self.pre_normalize:
            if norm_means is None or norm_stds is None:
                raise ValueError("norm_means and norm_stds must be provided if pre_normalize is True")
            if norm_means.shape[0] != total_dim or norm_stds.shape[0] != total_dim:
                raise ValueError(f"norm_means and norm_stds must have length {total_dim}")
            self.norm_means: np.ndarray = norm_means
            self.norm_stds: np.ndarray = norm_stds

        # Deterministically generate fixed projection vectors u_j and v_j for each qubit, these are unit vectors in R^(total_dim).
        # For u_vectors:
        u_matrix: np.ndarray = np.arange(1, total_dim * self.n_qubits + 1, dtype=float).reshape(total_dim, self.n_qubits)
        Q_u, _ = np.linalg.qr(u_matrix)
        # Q_u is (total_dim x n_qubits), so take its transpose to get an array of shape (n_qubits, total_dim)
        self.u_vectors: np.ndarray = Q_u.T
        
        # For v_vectors, use an offset sequence to ensure they are different.
        v_matrix: np.ndarray = np.arange(total_dim * self.n_qubits + 1, 2 * total_dim * self.n_qubits + 1, dtype=float).reshape(total_dim, self.n_qubits)
        Q_v, _ = np.linalg.qr(v_matrix)
        self.v_vectors: np.ndarray = Q_v.T

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cascade Overlap with Skip Entanglement Map (Normalized Projection Variant).
        
        The 80-dimensional input x is partitioned into segments. For each qubit, local encoding is performed by applying 
        an R_y rotation followed by an R_z rotation for each of the 8 features in its segment. Optionally, each segment can 
        be pre-normalized using fixed statistics. Subsequently, a cascading stage applies an R_x gate and then an R_y gate with 
        rotation angles computed from the inner products of x with fixed projection vectors u_j and v_j, scaled by norm_const.
        Finally, a dual entanglement structure is applied: a ring entanglement (coupling adjacent qubits) and a skip entanglement 
        (coupling qubits that are 2 apart modulo n_qubits).
        
        Args:
            x (np.ndarray): Input data of shape (n_qubits * local_dim,), expected to be 80-dimensional.
        """
        total_dim: int = self.n_qubits * self.local_dim
        if x.shape[0] != total_dim:
            raise ValueError(f"Input x must have dimension {total_dim}, but got {x.shape[0]}")

        # Local encoding for each qubit
        for j in range(self.n_qubits):
            # Extract the segment for qubit j
            segment: np.ndarray = x[j * self.local_dim : (j + 1) * self.local_dim]
            
            # Optionally pre-normalize the segment using fixed means and stds
            if self.pre_normalize:
                segment = (segment - self.norm_means[j * self.local_dim : (j + 1) * self.local_dim]) 
                segment = segment / self.norm_stds[j * self.local_dim : (j + 1) * self.local_dim]
            
            # Apply two sequential rotations for each feature in the local segment
            for feature_val in segment:
                qml.RY(phi=self.ry_factor * feature_val, wires=[j])
                qml.RZ(phi=self.rz_factor * feature_val, wires=[j])
            
            # Cascading stage: global projections using fixed unit vectors u_j and v_j computed over the full input x
            inner_u: float = np.dot(self.u_vectors[j], x)
            inner_v: float = np.dot(self.v_vectors[j], x)
            
            # Apply R_x rotation with angle scaled by norm_const
            qml.RX(phi=(self.rx_proj_factor * inner_u) / self.norm_const, wires=[j])
            # Apply additional R_y rotation with angle scaled by norm_const
            qml.RY(phi=(self.ry_proj_factor * inner_v) / self.norm_const, wires=[j])

        # Entanglement Layers
        # Ring entanglement: Apply CZ between each qubit and its neighbor (with wrap-around)
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])
        
        # Skip entanglement: Apply CZ between qubit j and qubit (j+2) modulo n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 2) % self.n_qubits])
