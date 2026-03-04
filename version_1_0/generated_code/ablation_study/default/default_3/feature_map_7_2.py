import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DecoupledGlobalLocalMapIQR(BaseFeatureMap):
    """
    Decoupled Global–Local Map with IQR-Based Scaling and Median-IQR Entanglement

    This feature map encodes an 80-dimensional PCA-reduced input in two successive encoding phases
    followed by a post-encoding fixed entanglement layer.

    Global Encoding:
      For each qubit j (j = 0,...,9), a fixed projection vector v_j is used to compute the inner product <v_j, x>.
      An R_y rotation is applied with an angle:
          π * <v_j, x> * S_global(j),
      where S_global(j) = (λ_global[j] - Q1_global) / IQR_global, with λ_global obtained from PCA eigenvalues
      (simulated here via a linear spacing of 10 values).

    Local Encoding:
      The 80-dimensional input is partitioned into 10 segments (8 features per qubit). For each qubit j, its segment
      is encoded by applying, for each feature i (global index = 8*j + k), sequential rotations:
          R_z((π/2) * α_i * x_i) followed by R_y(π * α_i * x_i),
      where α_i = (λ_local[i] - Q1_local) / IQR_local, with λ_local simulated as 80 PCA eigenvalues.

    Post-Encoding Fixed Entanglement:
      A standard cyclic CZ ring is applied across the 10 qubits. In addition, extra CZ gates are added between
      non-adjacent qubit pairs for which a covariance-like measure
          cov(j, l) = 1 - |λ_global[j] - λ_global[l]|,
      exceeds a fixed threshold T_fixed, determined robustly as:
          T_fixed = median(cov) + IQR(cov).

    All parameters (projection vectors, scaling factors, and threshold) are fixed and non-trainable.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42) -> None:
        """Initialize the Decoupled Global–Local Map with IQR-Based Scaling and Median-IQR Entanglement.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (suitable for a 10-qubit simulator).
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_local = n_local
        self.random_seed = random_seed

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80.")

        # ----- Global Encoding Setup -----
        # Simulate PCA eigenvalues for global encoding (one value per qubit)
        self.lambda_global = np.linspace(1.0, 0.2, num=self.n_qubits)  # shape: (10,)
        Q1_global = np.percentile(self.lambda_global, 25)
        Q3_global = np.percentile(self.lambda_global, 75)
        IQR_global = Q3_global - Q1_global if (Q3_global - Q1_global) != 0 else 1.0
        # Compute robust scaling factors S_global for each qubit
        self.S_global = (self.lambda_global - Q1_global) / IQR_global

        # Generate fixed projection vectors v_j for global encoding
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q_mat, _ = np.linalg.qr(random_matrix)  # Orthonormal columns of shape (80, 10)
        self.p_vectors = np.empty_like(q_mat)
        for j in range(self.n_qubits):
            # Weight the projection vector by S_global(j)
            self.p_vectors[:, j] = self.S_global[j] * q_mat[:, j]

        # ----- Local Encoding Setup -----
        # Simulate PCA eigenvalues for local encoding (one per input feature; 80 values)
        self.lambda_local = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # shape: (80,)
        Q1_local = np.percentile(self.lambda_local, 25)
        Q3_local = np.percentile(self.lambda_local, 75)
        IQR_local = Q3_local - Q1_local if (Q3_local - Q1_local) != 0 else 1.0
        # Compute robust scaling factors α_i for local encoding
        self.alpha = (self.lambda_local - Q1_local) / IQR_local

        # ----- Fixed Entanglement Setup -----
        # Compute a covariance-like measure between non-adjacent qubit pairs based on global eigenvalues
        cov_list = []
        pair_indices = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent pairs (including cyclic adjacent: qubit 0 and qubit n_qubits-1)
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                cov_val = 1.0 - abs(self.lambda_global[j] - self.lambda_global[l])
                cov_list.append(cov_val)
                pair_indices.append((j, l))
        cov_array = np.array(cov_list)
        if cov_array.size > 0:
            median_cov = np.median(cov_array)
            Q1_cov = np.percentile(cov_array, 25)
            Q3_cov = np.percentile(cov_array, 75)
            IQR_cov = Q3_cov - Q1_cov if (Q3_cov - Q1_cov) != 0 else 1.0
            self.T_fixed = median_cov + IQR_cov
        else:
            self.T_fixed = 0
        
        # Determine extra entanglement pairs: non-adjacent qubit pairs with cov > T_fixed
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_array):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Decoupled Global–Local Map with IQR-Based Scaling and
        Median-IQR Entanglement.

        The encoding process is divided into two phases followed by a post-encoding entanglement stage:
          1. Global Encoding: For each qubit j, apply an R_y rotation with angle
                 π * <p_j, x>,
             where <p_j, x> is computed using the fixed projection vector p_j (which incorporates S_global(j)).

          2. Local Encoding: Partition the input x (80-dimensional) into 10 segments (8 features per qubit).
             For each qubit j and each feature (global index i = 8*j + k), apply sequential rotations:
                 R_z((π/2) * α_i * x_i) followed by R_y(π * α_i * x_i).

          3. Fixed Entanglement: Apply a standard cyclic ring of CZ gates connecting neighboring qubits,
             then add extra CZ gates for non-adjacent qubit pairs (j, l) for which the covariance-like measure
                 cov(j, l) = 1 - |λ_global[j] - λ_global[l]| exceeds T_fixed.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            proj = float(np.dot(self.p_vectors[:, j], x))
            qml.RY(phi=np.pi * proj, wires=[j])

        # Phase 2: Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi=(np.pi / 2) * self.alpha[idx] * feature_val, wires=[j])
                qml.RY(phi=np.pi * self.alpha[idx] * feature_val, wires=[j])

        # Phase 3: Fixed Entanglement
        # Standard cyclic ring of CZ gates
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        # Additional CZ gates for non-adjacent qubit pairs
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])
