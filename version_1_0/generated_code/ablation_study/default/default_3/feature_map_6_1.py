import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below as needed


class InterleavedGlobalEntanglementLocalMap(BaseFeatureMap):
    """Interleaved Global-Entanglement-Local Map with Fixed Threshold feature map.

    This feature map processes an 80-dimensional PCA-reduced input in three stages:
      1. Global Encoding:
         For each qubit j, a fixed projection vector p_j is used to compute the inner product <p_j, x>.
         An R_y rotation is then applied with angle:
            π * <p_j, x>
         scaled by a robustly normalized factor S_global(j) derived from PCA eigenvalues.

      2. Entanglement:
         A fixed entanglement layer U_ent is interposed. It consists of a standard cyclic CZ ring (connecting
         neighboring qubits) and additional CZ gates between non-adjacent qubit pairs (j, l) for which a
         covariance-like measure (computed from the global PCA eigenvalues) exceeds a fixed threshold T_fixed.
         T_fixed is determined via a robust statistic (median plus median absolute deviation) on the covariance
         values.

      3. Local Encoding:
         The input is partitioned into 10 segments (8 features per qubit). For each qubit j and its kth feature
         (with global index i = 8*j + k), a local encoding is applied using a sequential pair of rotations:
            - R_z with angle (π/2) * α_i * x_i
            - R_y with angle π * α_i * x_i
         where α_i are robustly normalized scaling factors derived from the corresponding PCA components.

    All parameters (projection vectors, scaling factors, and covariance thresholds) are fixed and non-trainable.
    This design interleaves global information encoding with structured entanglement before applying local detail encoding,
    which helps in preserving both holistic and fine-grained feature representations while mitigating noise in NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42) -> None:
        """Initialize the Interleaved Global-Entanglement-Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (for a 10-qubit simulator).
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_local = n_local
        self.random_seed = random_seed

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80.")

        # Global Encoding Setup
        # Simulate PCA eigenvalues for global encoding (one per qubit), e.g., linearly spaced between 1.0 and 0.2
        self.global_eig = np.linspace(1.0, 0.2, num=self.n_qubits)  # Shape: (n_qubits,)
        
        # Robust normalization of PCA eigenvalues using quantile-based min-max scaling
        low = np.percentile(self.global_eig, 5)
        high = np.percentile(self.global_eig, 95)
        if high - low == 0:
            self.S_global = np.ones(self.n_qubits)
        else:
            self.S_global = (self.global_eig - low) / (high - low)  # Robust scaling factors S_global(j)

        # Generate fixed projection vectors p_j for global encoding
        # Create a random matrix of shape (80, n_qubits) and orthonormalize its columns via QR decomposition
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q_mat, _ = np.linalg.qr(random_matrix)  # q_mat has shape (80, n_qubits) with orthonormal columns
        
        # Weight each projection vector by its corresponding robust scaling factor S_global(j)
        self.p_vectors = np.empty_like(q_mat)  # Shape: (80, n_qubits)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.S_global[j] * q_mat[:, j]

        # Dynamic Entanglement Setup
        # Compute a covariance-like measure for non-adjacent qubit pairs based on the global PCA eigenvalues
        cov_list = []
        pair_indices = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent pairs (including the cyclic pair between 0 and n_qubits-1)
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                # Define covariance as: cov(j,l) = 1 - |global_eig[j] - global_eig[l]|
                cov_val = 1.0 - abs(self.global_eig[j] - self.global_eig[l])
                cov_list.append(cov_val)
                pair_indices.append((j, l))

        cov_array = np.array(cov_list)
        if cov_array.size > 0:
            median_cov = np.median(cov_array)
            mad = np.median(np.abs(cov_array - median_cov))
            self.T_fixed = median_cov + mad  # Fixed threshold T_fixed
        else:
            self.T_fixed = 0

        # Determine extra entanglement pairs: those non-adjacent pairs with covariance exceeding T_fixed
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_list):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

        # Local Encoding Setup
        # Define robustly normalized scaling factors α_i for each of the 80 PCA components
        # For demonstration, use linear spacing from 1.0 to 0.1
        self.alpha = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # Shape: (80,)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Global-Entanglement-Local Map with Fixed Threshold.

        The circuit is executed in three interleaved stages:
          1. Global Encoding: For each qubit j, apply an R_y rotation with angle
                π * <p_j, x>,
             where p_j is the fixed projection vector and the scaling S_global(j) is already incorporated.
          2. Entanglement: Apply a cyclic CZ ring connecting neighboring qubits, and add extra CZ gates for
             non-adjacent qubit pairs for which the covariance exceeds T_fixed.
          3. Local Encoding: Partition x into 10 segments (8 features per qubit) and for each feature apply a
             sequential R_z and R_y rotation with angles scaled by α_i.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            # Compute the inner product <p_j, x>
            proj = float(np.dot(self.p_vectors[:, j], x))
            qml.RY(phi=np.pi * proj, wires=[j])

        # Phase 2: Entanglement
        # Apply standard cyclic ring of CZ gates
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        # Apply additional CZ gates for non-adjacent pairs selected by the fixed threshold
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])

        # Phase 3: Local Encoding
        # Partition the input into 10 segments (each with 8 features) and apply sequential local rotations
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi=(np.pi / 2) * self.alpha[idx] * feature_val, wires=[j])
                qml.RY(phi=np.pi * self.alpha[idx] * feature_val, wires=[j])
