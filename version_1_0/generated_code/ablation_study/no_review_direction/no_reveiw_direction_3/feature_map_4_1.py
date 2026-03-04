import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HadamardEnhancedExtendedEntanglementMap(BaseFeatureMap):
    """
    Hadamard Enhanced Extended Entanglement Map.

    This feature map encodes an 80-dimensional PCA-reduced MNIST input by dividing it into
    10 groups of 8 features each. For each qubit j, the local features are encoded using
    a sequential rotation:
      - First, an R_y rotation with angle π * C₍j,k₎ * x[8*j + k]
      - Then, an R_x rotation with angle (π/3) * C₍j,k₎ * x[8*j + k]
      - Finally, an R_z rotation with angle (π/2) * C₍j,k₎ * x[8*j + k]
    where C₍j,k₎ are fixed scaling constants derived from training statistics.

    After local encoding, a first global encoding stage applies an R_y rotation on each qubit with
    angle π * ⟨v_j, x⟩, where v_j is a fixed projection vector capturing global correlations.

    The circuit then implements a multi-layer entanglement network with the following layers:
      - U_ring: Conventional ring entanglement with CZ between qubits j and (j+1) mod n_qubits.
      - U_skip: Skip connections with CZ between qubits j and (j+2) mod n_qubits.
      - U_long: Long-range links with CZ between qubits j and (j+3) mod n_qubits.
      - U_ext: Extended layer with CZ between qubits j and (j+4) mod n_qubits.

    Finally, a secondary global encoding stage applies an R_x rotation on each qubit with
    angle π * ⟨h_j, x⟩, where h_j is derived from a complementary Hadamard basis, thus integrating
    extended global correlations.

    Overall, the circuit implements:

      Φ(x) = U_global2 · U_ext · U_long · U_skip · U_ring [ ⨂_{j=1}^{10} (
                (∏_{k=1}^{8} ( R_z((π/2)·C₍j,k₎·x[8*(j)+k] ) · R_x((π/3)·C₍j,k₎·x[8*(j)+k] ) · R_y(π·C₍j,k₎·x[8*(j)+k] ))
                · R_y(π · ⟨v_j, x⟩) ) ]
                with 
                  U_ring = ∏_{j=1}^{10} CZ_{j,(j+1)%10},
                  U_skip = ∏_{j=1}^{10} CZ_{j,(j+2)%10},
                  U_long = ∏_{j=1}^{10} CZ_{j,(j+3)%10},
                  U_ext  = ∏_{j=1}^{10} CZ_{j,(j+4)%10}, and
                  U_global2 = ⨂_{j=1}^{10} R_x(π · ⟨h_j, x⟩).

    Note: Although the design is general with respect to the number of qubits, the implementation
    is intended for a 10-qubit simulator with each qubit encoding 8 features (total 80 features).
    """

    def __init__(self, n_qubits: int, local_dim: int = 8, norm_constants: np.ndarray = None, seed: int = 42) -> None:
        """Initialize the Hadamard Enhanced Extended Entanglement Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) containing
                the pre-computed scaling constants C₍j,k₎. If None, an array of ones is used.
            seed (int, optional): Seed for reproducibility when generating fixed projection vectors.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For 10 qubits and local_dim 8, total_dim=80

        # Set normalization constants; if not provided, default to ones
        if norm_constants is None:
            self.norm_constants = np.ones((n_qubits, local_dim))
        else:
            if norm_constants.shape != (n_qubits, local_dim):
                raise ValueError(f"norm_constants must have shape ({n_qubits}, {local_dim})")
            self.norm_constants = norm_constants

        # Generate fixed projection vectors for the first global encoding stage (v vectors)
        # Create a random matrix of shape (total_dim, n_qubits) and perform QR decomposition
        rng = np.random.default_rng(seed)
        A = rng.standard_normal(size=(self.total_dim, n_qubits))
        Q, _ = np.linalg.qr(A)
        # Q is of shape (total_dim, n_qubits); transpose it to obtain an array of shape (n_qubits, total_dim)
        self.v_vectors = Q.T  # Each row v_vectors[j] is used for qubit j

        # Generate fixed projection vectors h from a complementary Hadamard basis for the final global stage
        # Here, we simulate a Hadamard-like basis by generating ±1 vectors normalized to unit norm.
        rng_h = np.random.default_rng(seed + 1)
        self.h_vectors = np.array([
            rng_h.choice(a=[-1, 1], size=self.total_dim).astype(float) / np.sqrt(self.total_dim)
            for _ in range(n_qubits)
        ])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hadamard Enhanced Extended Entanglement Map.

        The input x is assumed to be an array of shape (n_qubits * local_dim,) (typically 80-dimensional).
        For each qubit j, the following operations are performed:
          1. Local encoding of the 8 features in its group:
             - For each feature k, apply R_y(π * C₍j,k₎ * x[8*j + k]),
               then R_x((π/3) * C₍j,k₎ * x[8*j + k]), and finally R_z((π/2) * C₍j,k₎ * x[8*j + k]).
          2. First global encoding stage:
             - Apply R_y with angle π * ⟨v_j, x⟩.
          3. Multi-layer entanglement:
             - Ring connectivity: CZ between qubit j and (j+1) mod n_qubits.
             - Skip connectivity: CZ between qubit j and (j+2) mod n_qubits.
             - Long-range connectivity: CZ between qubit j and (j+3) mod n_qubits.
             - Extended connectivity: CZ between qubit j and (j+4) mod n_qubits.
          4. Second global encoding stage:
             - Apply R_x with angle π * ⟨h_j, x⟩.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * local_dim,). For 10 qubits and local_dim 8, shape is (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Local encoding: apply sequential rotations for each feature of each qubit
        for j in range(self.n_qubits):
            for k in range(self.local_dim):
                idx = j * self.local_dim + k
                scale = self.norm_constants[j, k]
                # First rotation: R_y(π * C₍j,k₎ * x[idx])
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                # Second rotation: R_x((π/3) * C₍j,k₎ * x[idx])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                # Third rotation: R_z((π/2) * C₍j,k₎ * x[idx])
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])

            # First global encoding stage: R_y rotation with angle π * ⟨v_j, x⟩
            angle_v = np.pi * np.dot(self.v_vectors[j], x)
            qml.RY(phi=angle_v, wires=[j])

        # Entanglement layers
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

        # Second global encoding stage: apply R_x rotation with angle π * ⟨h_j, x⟩ on each qubit
        for j in range(self.n_qubits):
            angle_h = np.pi * np.dot(self.h_vectors[j], x)
            qml.RX(phi=angle_h, wires=[j])
