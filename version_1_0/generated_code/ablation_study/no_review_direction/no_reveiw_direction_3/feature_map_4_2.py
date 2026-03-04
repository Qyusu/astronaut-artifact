import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FourierInterleavedCascadingMapWithExtendedGlobalEncoding(BaseFeatureMap):
    """
    Fourier-Interleaved Cascading Map with Extended Global Encoding.

    This feature map encodes an 80-dimensional PCA-reduced input by segmenting it into 10 groups of 8 features,
    corresponding to 10 qubits. For each qubit j (j=1,...,10), the local encoding is divided into two blocks:
      Block A (features 1–4): 
          Applies sequential rotations in the order: R_y, then R_x, then R_z, with angles
          π * C_(j,k) * x, (π/3) * C_(j,k) * x, and (π/2) * C_(j,k) * x respectively.
      An intermediate global encoding follows Block A via an R_y rotation with angle π * ⟨f_j, x⟩,
      where f_j is a fixed Fourier projection vector optimized offline.
      Block B (features 5–8): 
          Applies sequential rotations in the order: R_z, then R_x, then R_y, with angles
          (π/2) * C_(j,k) * x, (π/3) * C_(j,k) * x, and π * C_(j,k) * x respectively.

    After local encoding on each qubit, an extended entanglement network is applied consisting of:
      - Ring connections: CZ between qubit j and (j+1) mod 10.
      - Skip connections: CZ between qubit j and (j+2) mod 10.
      - Long-range connections: CZ between qubit j and (j+3) mod 10.
      - Extended connections: CZ between qubit j and (j+4) mod 10.

    Finally, a secondary global encoding stage applies an R_z rotation on each qubit with angle
    π * ⟨g_j, x⟩, where g_j is a fixed projection vector derived offline.

    The overall circuit implements:

      Φ(x) = U_global2 · U_ext · U_long · U_skip · U_ring  ⨂_{j=1}^{10} [
                (∏_{k=1}^{4} ( R_y(π·C_{j,k}·x_{8(j-1)+k}) · R_x((π/3)·C_{j,k}·x_{8(j-1)+k}) · R_z((π/2)·C_{j,k}·x_{8(j-1)+k}) ))
                · R_y(π·⟨f_j,x⟩)
                · (∏_{k=5}^{8} ( R_z((π/2)·C_{j,k}·x_{8(j-1)+k}) · R_x((π/3)·C_{j,k}·x_{8(j-1)+k}) · R_y(π·C_{j,k}·x_{8(j-1)+k}) )) ]

      with the entanglement layers defined as:
          U_ring = ∏_{j=1}^{10} CZ_{j,(j+1)%10},
          U_skip = ∏_{j=1}^{10} CZ_{j,(j+2)%10},
          U_long = ∏_{j=1}^{10} CZ_{j,(j+3)%10},
          U_ext  = ∏_{j=1}^{10} CZ_{j,(j+4)%10}, and
          U_global2 = ⨂_{j=1}^{10} R_z(π·⟨g_j,x⟩).

    Note: Although the design is generally independent of the number of qubits, this implementation
    is executed on a 10-qubit simulator, implying 10 groups of 8 features (total 80 features).
    """

    def __init__(self, n_qubits: int, local_dim: int = 8, norm_constants: np.ndarray = None, seed: int = 42) -> None:
        """Initialize the Fourier-Interleaved Cascading Map with Extended Global Encoding.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) containing
                the fixed scaling constants C_(j,k). If None, an array of ones is used.
            seed (int, optional): Seed for reproducibility in generating fixed projection vectors.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For 10 qubits and 8 features per qubit, total_dim = 80

        # Set normalization constants; if not provided, default to ones
        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        # Generate fixed Fourier projection vectors f for the intermediate global encoding.
        # Here, we use cosine functions to simulate Fourier projections.
        self.f_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            # Using (j+1) to avoid zero frequency; create a cosine basis vector
            vec = np.cos(2 * np.pi * (j + 1) * np.arange(self.total_dim) / self.total_dim)
            # Normalize the vector
            vec_norm = np.linalg.norm(vec)
            self.f_vectors[j] = vec / vec_norm if vec_norm != 0 else vec

        # Generate fixed complementary projection vectors g for the secondary global encoding.
        # Here, we use sine functions as complementary projections.
        self.g_vectors = np.zeros((n_qubits, self.total_dim))
        for j in range(n_qubits):
            vec = np.sin(2 * np.pi * (j + 1) * np.arange(self.total_dim) / self.total_dim)
            vec_norm = np.linalg.norm(vec)
            self.g_vectors[j] = vec / vec_norm if vec_norm != 0 else vec

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fourier-Interleaved Cascading Map with Extended Global Encoding.

        The input x must be an array of shape (n_qubits * local_dim,). For 10 qubits and local_dim of 8, x should be 80-dimensional.
        For each qubit j, the following operations are applied:
          1. Block A (features 1–4):
             For k in 0 to 3, apply:
               - R_y with angle π * C_(j,k) * x[8*j + k]
               - R_x with angle (π/3) * C_(j,k) * x[8*j + k]
               - R_z with angle (π/2) * C_(j,k) * x[8*j + k]
          2. Intermediate global encoding:
             Apply R_y with angle π * ⟨f_j, x⟩ on qubit j.
          3. Block B (features 5–8):
             For k in 4 to 7, apply:
               - R_z with angle (π/2) * C_(j,k) * x[8*j + k]
               - R_x with angle (π/3) * C_(j,k) * x[8*j + k]
               - R_y with angle π * C_(j,k) * x[8*j + k]
          4. Global entanglement layers (applied across all qubits):
             - Ring connectivity: CZ between qubit j and (j+1) mod n_qubits.
             - Skip connectivity: CZ between qubit j and (j+2) mod n_qubits.
             - Long-range connectivity: CZ between qubit j and (j+3) mod n_qubits.
             - Extended connectivity: CZ between qubit j and (j+4) mod n_qubits.
          5. Secondary global encoding:
             Apply R_z with angle π * ⟨g_j, x⟩ on each qubit.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * local_dim,). For 10 qubits and local_dim 8, shape is (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Local encoding on each qubit
        for j in range(self.n_qubits):
            # Block A: process features 1-4 (indices 0 to 3 for each group)
            for k in range(0, 4):
                idx = j * self.local_dim + k
                scale = self.norm_constants[j, k]
                # Apply R_y rotation: angle = π * C_(j,k) * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Apply R_x rotation: angle = (π/3) * C_(j,k) * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Apply R_z rotation: angle = (π/2) * C_(j,k) * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])

            # Intermediate global encoding: R_y with angle = π * ⟨f_j, x⟩
            angle_f = np.pi * np.dot(self.f_vectors[j], x)
            qml.RY(phi=angle_f, wires=[j])

            # Block B: process features 5-8 (indices 4 to 7 for each group)
            for k in range(4, 8):
                idx = j * self.local_dim + k
                scale = self.norm_constants[j, k]
                # Apply R_z rotation: angle = (π/2) * C_(j,k) * x[idx]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                # Apply R_x rotation: angle = (π/3) * C_(j,k) * x[idx]
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Apply R_y rotation: angle = π * C_(j,k) * x[idx]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])

        # Global entanglement layers
        # Ring connectivity: CZ between qubit j and qubit (j+1) mod n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])

        # Skip connectivity: CZ between qubit j and qubit (j+2) mod n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 2) % self.n_qubits])

        # Long-range connectivity: CZ between qubit j and qubit (j+3) mod n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 3) % self.n_qubits])

        # Extended connectivity: CZ between qubit j and qubit (j+4) mod n_qubits
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 4) % self.n_qubits])

        # Secondary global encoding: apply R_z with angle = π * ⟨g_j, x⟩ on each qubit
        for j in range(self.n_qubits):
            angle_g = np.pi * np.dot(self.g_vectors[j], x)
            qml.RZ(phi=angle_g, wires=[j])
