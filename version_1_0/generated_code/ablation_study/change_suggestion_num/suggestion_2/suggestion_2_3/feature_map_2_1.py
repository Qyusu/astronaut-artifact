import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# New imports can be added below if needed


class HybridGlobalLocalHierarchicalMap(BaseFeatureMap):
    """Hybrid Global-Local Hierarchical Map feature map.

    This feature map partitions the 80-dimensional PCA-reduced input into local groups and applies sequential rotations
    to encode both local and global information. For each qubit, a series of local RY and RZ rotations is applied based
    on the corresponding group of features, followed by a global mixing RY rotation whose angle is determined by the inner
    product of the input with a fixed orthonormal vector. Finally, a hierarchical entanglement strategy is employed via
    two layers of CZ gates: one connecting neighboring qubits in a ring topology and another connecting qubits two positions
    apart. 

    The implemented circuit follows the structure:
    
    Φ(x) = U_ent^(2) U_ent^(1) ( ⨂_{j=1}^{n_qubits} [ (∏_{k=1}^{group_size} ( RY(π * x_k) then RZ((π/2) * x_k) ))
           RY(π * ⟨v_j, x⟩) ] ) |0⟩^(⊗n_qubits)

    where each v_j ∈ ℝ^80 is a fixed orthonormal vector used for the global mixing of features.
    """

    def __init__(self, n_qubits: int, seed: int = 42,
                 local_y_scale: float = np.pi,
                 local_z_scale: float = np.pi / 2,
                 global_y_scale: float = np.pi) -> None:
        """Initialize the Hybrid Global-Local Hierarchical Map feature map.

        Args:
            n_qubits (int): Number of qubits. (For this map, the input of dimension 80 is partitioned evenly among the qubits.)
            seed (int, optional): Random seed for generating fixed global mixing vectors. Defaults to 42.
            local_y_scale (float, optional): Scaling factor for local RY rotations (multiplied by π by default). Defaults to np.pi.
            local_z_scale (float, optional): Scaling factor for local RZ rotations (multiplied by π/2 by default). Defaults to np.pi/2.
            global_y_scale (float, optional): Scaling factor for the global mixing RY rotation. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.seed: int = seed
        self.local_y_scale: float = local_y_scale
        self.local_z_scale: float = local_z_scale
        self.global_y_scale: float = global_y_scale

        # Determine the group size by partitioning 80 features evenly among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

        # Generate fixed orthonormal global mixing vectors for each qubit.
        # Each global vector is an 80-dimensional vector.
        rng = np.random.default_rng(self.seed)
        # Create a random 80 x n_qubits matrix
        A = rng.normal(size=(80, self.n_qubits))
        # Perform QR decomposition to obtain orthonormal columns
        Q, _ = np.linalg.qr(A)
        # Store each column as a global vector for each qubit
        self.global_vectors = [Q[:, j] for j in range(self.n_qubits)]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map based on an 80-dimensional input.

        The input is first normalized to unit norm. It is then partitioned into groups of features for local encoding on each qubit.
        For each qubit:
          - Local rotations: For each feature in its group, apply a RY rotation with angle (π * feature) followed by a RZ rotation with angle ((π/2) * feature).
          - Global mixing: Compute the inner product of the full normalized input with a fixed orthonormal vector and apply an additional RY rotation.
        Finally, two hierarchical entanglement layers are applied using CZ gates in ring and skip-two topologies.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Normalize the input vector to unit norm
        norm = np.linalg.norm(x)
        if norm > 0:
            x_norm = x / norm
        else:
            x_norm = x

        # Apply local rotations and global mixing for each qubit
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            # Apply sequential local rotations for features assigned to qubit j
            for k in range(start_idx, end_idx):
                # Local RY rotation with angle π * feature_value
                qml.RY(phi=self.local_y_scale * x_norm[k], wires=j)
                # Local RZ rotation with angle (π/2) * feature_value
                qml.RZ(phi=self.local_z_scale * x_norm[k], wires=j)

            # Global mixing: compute inner product with the fixed orthonormal vector for qubit j
            inner_product = np.dot(self.global_vectors[j], x_norm)
            qml.RY(phi=self.global_y_scale * inner_product, wires=j)

        # Hierarchical entanglement layer 1: Ring topology using CZ gates
        for j in range(self.n_qubits):
            neighbor = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, neighbor])

        # Hierarchical entanglement layer 2: Skip-one (connections between qubits two apart)
        for j in range(self.n_qubits):
            neighbor = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, neighbor])
