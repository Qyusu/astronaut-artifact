import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DecoupledGlobalLocalMap(BaseFeatureMap):
    """Decoupled Global-Local Map with Post-Encoding Fixed Entanglement feature map.

    This feature map is organized in three phases:
      1. Global Encoding:
         Each qubit j (j = 0,...,9) is rotated by an R_y gate with an angle equal to
             π * <p_j, x> * S_global(j),
         where p_j is a fixed projection vector (obtained via QR decomposition) and S_global(j) is a robust
         min–max normalized PCA eigenvalue for qubit j.

      2. Local Encoding:
         The 80-dimensional input is partitioned into 10 segments (8 features per qubit). For each qubit j,
         the corresponding segment is encoded by applying, in sequence, for each feature i in the segment:
             R_z((π/2) * α_i * x_i) followed by R_y(π * α_i * x_i),
         where α_i are robustly normalized scaling factors (derived from PCA components).

      3. Post-Encoding Fixed Entanglement:
         A fixed entanglement layer is applied after the encoding. It consists of a standard cyclic ring of
         CZ gates (connecting nearest neighbors) and additional CZ gates between non-adjacent qubit pairs
         (j, l) for which a covariance-like measure, computed as 1 - |global_eig[j] - global_eig[l]|, exceeds a
         fixed threshold T_fixed (determined robustly via a quantile-based statistic).
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42) -> None:
        """Initialize the Decoupled Global-Local Map feature map.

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

        # ---------------- Global Encoding Setup ----------------
        # Simulate PCA eigenvalues for global encoding for each qubit (for example, linearly spaced between 1.0 and 0.2)
        self.global_eig = np.linspace(1.0, 0.2, num=self.n_qubits)  # Shape: (n_qubits,)

        # Robust min–max normalization using quantile-based scaling (5th and 95th percentiles)
        low_q = np.percentile(self.global_eig, 5)
        high_q = np.percentile(self.global_eig, 95)
        if high_q - low_q == 0:
            self.S_global = np.ones(self.n_qubits)
        else:
            self.S_global = (self.global_eig - low_q) / (high_q - low_q)  # S_global(j) for each qubit

        # Generate fixed projection vectors p_j for global encoding
        # Create a random matrix of shape (80, n_qubits) and perform QR decomposition for orthonormal columns
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q_mat, _ = np.linalg.qr(random_matrix)  # q_mat has shape (80, n_qubits)
        # Weight each projection vector by its corresponding scaling factor S_global(j)
        self.p_vectors = np.empty_like(q_mat)  # Shape: (80, n_qubits)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.S_global[j] * q_mat[:, j]

        # ---------------- Local Encoding Setup ----------------
        # Define robustly normalized scaling factors α_i for each of the 80 PCA components
        # For demonstration, we use a simple linear spacing from 1.0 to 0.1
        self.alpha = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # Shape: (80,)

        # ---------------- Fixed Entanglement Setup ----------------
        # Compute a covariance-like measure between non-adjacent qubit pairs based on global_eig
        cov_list = []
        pair_indices = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent pairs (including cyclic adjacent: qubit 0 and n_qubits-1)
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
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

        # Determine extra entanglement pairs based on the fixed threshold
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_array):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Decoupled Global-Local Map with Post-Encoding Fixed Entanglement.

        The circuit is executed in three phases:
          1. Global Encoding: For each qubit j, apply an R_y rotation with angle
                π * <p_j, x>,
             where <p_j, x> is the inner product computed using the fixed projection vector p_j (which already
             incorporates the robust scaling factor S_global(j)).

          2. Local Encoding: Partition the input x into 10 segments (8 features per qubit). For each qubit j and
             for each feature k (with global index i = 8*j + k), apply sequential rotations:
                - R_z with angle (π/2) * α_i * x_i
                - R_y with angle π * α_i * x_i

          3. Fixed Entanglement: Apply a standard cyclic ring of CZ gates connecting neighboring qubits,
             then add extra CZ gates for non-adjacent qubit pairs determined by the condition cov(j,l) > T_fixed.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            # Compute inner product <p_j, x>
            proj = float(np.dot(self.p_vectors[:, j], x))
            # Apply R_y rotation with angle π * proj on qubit j
            qml.RY(phi=np.pi * proj, wires=[j])

        # Phase 2: Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                # Apply R_z rotation with angle (π/2) * α_i * x_i
                qml.RZ(phi=(np.pi / 2) * self.alpha[idx] * feature_val, wires=[j])
                # Apply R_y rotation with angle π * α_i * x_i
                qml.RY(phi=np.pi * self.alpha[idx] * feature_val, wires=[j])

        # Phase 3: Fixed Entanglement
        # Standard cyclic ring of CZ gates
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
        # Additional CZ gates for non-adjacent qubit pairs
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])
