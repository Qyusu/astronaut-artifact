import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CascadingOverlapExtendedGlobalEntanglementMap(BaseFeatureMap):
    """
    Cascading Overlap with Extended Global Entanglement Map.

    This feature map partitions an 80-dimensional input (PCA-reduced MNIST data) into 10 groups of 8 features each.
    Each group is normalized using segment-specific constants C_{j,k}, ensuring that the rotation angles remain in a linear regime.

    Local encoding on each qubit (j) is performed by applying two consecutive rotation gates on each feature k:
      - R_y with angle π * C_{j,k} * x_{8*(j)+k}
      - R_z with angle (π/2) * C_{j,k} * x_{8*(j)+k}

    After local encoding, an overlapping global stage is applied where each qubit undergoes:
      - R_x with angle π * ⟨u_j, x⟩
      - R_y with angle π * ⟨v_j, x⟩
    The fixed projection vectors u_j and v_j are selected from an orthonormal basis, ensuring distinct global features are captured.

    Next, an extended entanglement network is applied via three layers:
      - Ring entanglement: CZ between adjacent qubits (j and j+1 mod n_qubits)
      - Skip entanglement: CZ between qubits two apart (j and j+2 mod n_qubits)
      - Long-range entanglement: CZ between qubits three apart (j and j+3 mod n_qubits)

    Finally, a secondary cascading stage applies a final R_z rotation on each qubit with angle π * ⟨p_j, x⟩, where p_j is an additional
    fixed projection vector (also selected from an orthonormal basis), further reinforcing global correlations.
    
    The overall circuit is given by:
      Φ(x) = U_final · U_long · U_skip · U_ring [ ⨂_{j=1}^{10} ( (∏_{k=1}^{8} ( R_z((π/2)*C_{j,k}*x_{8(j-1)+k} ) R_y(π*C_{j,k}*x_{8(j-1)+k}) )) · R_x(π⟨u_j, x⟩) · R_y(π⟨v_j, x⟩) ) ] |0⟩^⊗10
    where
      U_ring = ∏_{j=1}^{10} CZ_{j,j+1},
      U_skip = ∏_{j=1}^{10} CZ_{j,j+2},
      U_long = ∏_{j=1}^{10} CZ_{j,j+3}, and
      U_final = ⨂_{j=1}^{10} R_z(π⟨p_j, x⟩).
    """

    def __init__(self, n_qubits: int, local_dim: int = 8, 
                 norm_constants: np.ndarray = None, 
                 seed: int = 42) -> None:
        """Initialize the Cascading Overlap with Extended Global Entanglement Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input with local_dim=8, this should be 10.
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): A (n_qubits x local_dim) array of normalization constants C_{j,k}.
                If None, defaults to an array of ones.
            seed (int, optional): Seed for random number generation used in constructing fixed projection vectors. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        total_dim: int = self.n_qubits * self.local_dim  # should be 80 for our case

        # Set normalization constants; if not provided, use ones
        if norm_constants is None:
            self.norm_constants: np.ndarray = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        # Generate fixed projection vectors (u, v, p) from an orthonormal basis of R^(total_dim)
        # We need 3 vectors per qubit, so 3*n_qubits total (i.e., 30 vectors for 10 qubits) in R^80
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(total_dim, 3 * n_qubits))
        # Perform QR decomposition to obtain an orthonormal set of vectors
        Q, _ = np.linalg.qr(A)
        # Q has shape (total_dim, 3*n_qubits); assign columns to u, v, p respectively
        self.u_vectors = np.zeros((n_qubits, total_dim))
        self.v_vectors = np.zeros((n_qubits, total_dim))
        self.p_vectors = np.zeros((n_qubits, total_dim))

        for j in range(n_qubits):
            # Use the first n_qubits columns for u_vectors
            self.u_vectors[j] = Q[:, j]
            # Use the next n_qubits columns for v_vectors
            self.v_vectors[j] = Q[:, j + n_qubits]
            # Use the final n_qubits columns for p_vectors
            self.p_vectors[j] = Q[:, j + 2 * n_qubits]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cascading Overlap with Extended Global Entanglement Map.

        The input x is assumed to be an 80-dimensional vector. It is partitioned into 10 segments of 8 features each.
        For each qubit j, local rotations are applied using the segment-specific normalization constants:
          - R_y(π * C_{j,k} * x[8*j + k])
          - R_z((π/2) * C_{j,k} * x[8*j + k]) for k = 0,...,7
        Next, an overlapping global stage applies:
          - R_x(π * ⟨u_j, x⟩)
          - R_y(π * ⟨v_j, x⟩)
        Then, three entanglement layers are applied:
          - Ring connectivity: CZ between qubit j and (j+1) mod n_qubits
          - Skip connectivity: CZ between qubit j and (j+2) mod n_qubits
          - Long-range connectivity: CZ between qubit j and (j+3) mod n_qubits
        Finally, a cascading final stage applies an R_z rotation with angle π * ⟨p_j, x⟩ per qubit.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * local_dim,), expected to be 80-dimensional.
        """
        total_dim: int = self.n_qubits * self.local_dim
        if x.shape[0] != total_dim:
            raise ValueError(f"Input x must have dimension {total_dim}, but got {x.shape[0]}")

        # Local encoding: apply feature-specific rotations for each qubit
        for j in range(self.n_qubits):
            for k in range(self.local_dim):
                idx: int = j * self.local_dim + k
                scale: float = self.norm_constants[j, k]
                # First, apply R_y rotation
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Then, apply R_z rotation
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])

            # Global overlapping stage:
            # Apply R_x rotation with angle π⟨u_j, x⟩
            angle_u: float = np.pi * np.dot(self.u_vectors[j], x)
            qml.RX(phi=angle_u, wires=[j])
            # Apply R_y rotation with angle π⟨v_j, x⟩
            angle_v: float = np.pi * np.dot(self.v_vectors[j], x)
            qml.RY(phi=angle_v, wires=[j])

        # Entanglement Layers
        # Ring entanglement: CZ between qubit j and qubit (j+1) mod n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])

        # Skip entanglement: CZ between qubit j and qubit (j+2) mod n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 2) % self.n_qubits])

        # Long-range entanglement: CZ between qubit j and qubit (j+3) mod n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 3) % self.n_qubits])

        # Final cascading stage: apply an R_z rotation with angle π⟨p_j, x⟩ on each qubit
        for j in range(self.n_qubits):
            angle_p: float = np.pi * np.dot(self.p_vectors[j], x)
            qml.RZ(phi=angle_p, wires=[j])
