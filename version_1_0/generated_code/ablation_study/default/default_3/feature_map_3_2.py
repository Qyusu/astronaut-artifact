import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class VariancePartitionedGlobalLocalMap(BaseFeatureMap):
    """Variance-Partitioned Global/Local Map with Structured Entanglement feature map.

    This feature map encodes an 80-dimensional input in two stages based on PCA variance partitioning.
    
    Global Encoding:
      For each qubit j, a fixed orthonormal projection vector v_j is assigned. The effective projection
      is computed by weighting v_j elementwise by fixed scaling factors (γ) derived from PCA variance groups.
      The qubit is then rotated about the y-axis using an angle:
          angle = π * ⟨ v_j * γ, x ⟩.

    Local Encoding:
      The input is divided into 10 segments (8 features per qubit). For qubit j and its k-th local feature (index
      i = 8*j + k), sequential rotations are applied:
          R_z( (π/2) * γ_i * x_i ) followed by R_y( π * γ_i * x_i ).

    Structured Entanglement:
      A standard ring entanglement layer is implemented via CZ gates on adjacent qubits. In addition, extra
      controlled-Z connections are selectively activated between non-adjacent qubits based on a dynamic
      threshold computed from effective PCA covariance values.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42) -> None:
        """Initialize the Variance-Partitioned Global/Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10, suitable for a 10-qubit simulator.
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.random_seed: int = random_seed

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80 to match the input dimension.")

        # Rotation scaling factors
        self.global_scale: float = np.pi       # For global R_y rotations
        self.local_rz_scale: float = np.pi / 2   # For local R_z rotations
        self.local_ry_scale: float = np.pi       # For local R_y rotations

        # Initialize fixed orthonormal projection vectors for global encoding.
        # Generate a random matrix of shape (80, n_qubits) and perform QR decomposition to get orthonormal columns.
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q, _ = np.linalg.qr(random_matrix)
        # Each column of 'q' is a global projection vector v_j (shape: 80).
        self.global_basis: np.ndarray = q  # Shape: (80, n_qubits)

        # Define fixed scaling factors γ for each PCA component based on variance partitioning.
        # Assume the PCA components are ordered by variance:
        #   Top 30% (first 24 components): high variance -> factor 1.2
        #   Next 40% (next 32 components): medium variance -> factor 1.0
        #   Remaining 30% (last 24 components): low variance -> factor 0.8
        self.gamma: np.ndarray = np.concatenate([
            np.full(24, 1.2),
            np.full(32, 1.0),
            np.full(24, 0.8)
        ])  # Shape: (80,)

        # Precompute effective global vectors for structured entanglement by weighting the global basis with γ.
        # For each qubit j: v'_j = γ * v_j (elementwise multiplication)
        effective_vectors = self.global_basis * self.gamma[:, None]  # Shape: (80, n_qubits)
        # Compute the effective covariance matrix: for each pair (j, l), cov[j,l] = <v'_j, v'_l>
        self.effective_cov = np.dot(effective_vectors.T, effective_vectors)  # Shape: (n_qubits, n_qubits)

        # Determine additional entanglement links based on a dynamic threshold on the effective covariance.
        # Exclude adjacent qubit pairs (which are already connected in ring entanglement).
        extra_cov_values = []
        non_adjacent_pairs = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Check for adjacent pairs in a ring (including cyclic connection).
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                extra_cov_values.append(self.effective_cov[j, l])
                non_adjacent_pairs.append((j, l))
        if extra_cov_values:
            dynamic_threshold = np.percentile(np.array(extra_cov_values), 75)
        else:
            dynamic_threshold = 0

        # Store extra entanglement connections: only include pairs with covariance above the dynamic threshold.
        self.extra_entanglements = []
        for (j, l), cov_val in zip(non_adjacent_pairs, extra_cov_values):
            if cov_val > dynamic_threshold:
                self.extra_entanglements.append((j, l))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Partitioned Global/Local Map with Structured Entanglement.
        
        The encoding process is as follows:
          1. Global Encoding: For each qubit j, compute the weighted inner product with its fixed projection vector:
                 angle = π * ⟨ v_j * γ, x ⟩
             and apply an R_y rotation: R_y(angle).
          2. Local Encoding: Partition x into 10 segments (8 features each). For qubit j and its k-th feature (index = 8*j + k):
                 R_z((π/2) * γ[index] * x[index]) followed by R_y(π * γ[index] * x[index]).
          3. Structured Entanglement: First, apply a ring of CZ gates connecting adjacent qubits (cyclic), then add
             additional CZ gates for qubit pairs specified in the extra entanglement set.
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Global Encoding
        for j in range(self.n_qubits):
            # Compute effective projection for qubit j: elementwise multiply global_basis[:, j] with γ
            effective_vector = self.global_basis[:, j] * self.gamma
            projection = float(np.dot(effective_vector, x))
            qml.RY(phi=self.global_scale * projection, wires=[j])

        # Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_value = float(x[idx])
                # Apply R_z rotation with modulated angle
                qml.RZ(phi=self.local_rz_scale * self.gamma[idx] * feature_value, wires=[j])
                # Apply R_y rotation with modulated angle
                qml.RY(phi=self.local_ry_scale * self.gamma[idx] * feature_value, wires=[j])

        # Structured Entanglement: Standard ring connectivity
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Additional selective entanglement based on effective covariance
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])
