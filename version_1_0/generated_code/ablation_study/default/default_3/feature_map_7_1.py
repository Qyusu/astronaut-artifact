import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedGlobalIntermediateLocalMap(BaseFeatureMap):
    """Interleaved Global–Intermediate Local Map with IQR-Robust Entanglement feature map.

    This feature map processes an 80-dimensional PCA-reduced input in four sequential stages:
      1. Global Encoding:
         For each qubit j, a fixed projection vector p_j is used to compute the inner product <p_j, x>.
         An R_y rotation is applied with angle:
             π * <p_j, x> * S_global(j),
         where S_global(j) is computed via IQR-based min–max normalization of the PCA eigenvalues for global encoding.

      2. Intermediate Local Encoding:
         The input is partitioned into 10 segments of 8 features each. For each qubit j, the corresponding segment is
         preliminarily encoded by applying, for each feature i in that segment, an R_z rotation with angle:
             (π/2) * α_i * x_i,
         where α_i is computed via IQR-based normalization of the local PCA eigenvalues.

      3. Entanglement:
         A fixed entanglement layer U_ent is applied. It consists of a standard CZ ring (connecting adjacent qubits)
         supplemented by extra CZ gates between non-adjacent qubit pairs (j, l) for which the covariance-like measure
             cov(j,l) = 1 - |λ_global(j) - λ_global(l)|
         exceeds a robust threshold T_fixed, defined as:
             T_fixed = median(cov) + 1 * IQR(cov).

      4. Final Local Encoding:
         Finally, for each qubit j, the remaining local encoding is applied by executing, for each feature in its
         segment, an R_y rotation with angle:
             π * α_i * x_i.

    All parameters (projection vectors, scaling factors, and covariance thresholds) are fixed and non-trainable.
    The overall circuit implements:
        Φ(x) = U_final-local(x) · U_ent · U_intermediate-local(x) · U_global(x) |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, k_fixed: float = 1.0) -> None:
        """Initialize the Interleaved Global–Intermediate Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
            k_fixed (float): Multiplier for IQR in fixed threshold computation for entanglement. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_local = n_local
        self.random_seed = random_seed
        self.k_fixed = k_fixed

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80.")

        # ---------------- Global Encoding Setup ----------------
        # Simulate PCA eigenvalues for global encoding (one per qubit), e.g., linearly spaced between 1.0 and 0.2
        self.lambda_global = np.linspace(1.0, 0.2, num=self.n_qubits)  # shape: (n_qubits,)
        # Compute Q1 and Q3 for global eigenvalues
        Q1_global = np.percentile(self.lambda_global, 25)
        Q3_global = np.percentile(self.lambda_global, 75)
        IQR_global = Q3_global - Q1_global if Q3_global - Q1_global != 0 else 1
        # Robustly normalized scaling factors for global encoding
        self.S_global = (self.lambda_global - Q1_global) / IQR_global  

        # Generate fixed projection vectors p_j for global encoding
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q_mat, _ = np.linalg.qr(random_matrix)  # orthonormal columns, shape: (80, n_qubits)
        # Weight each column by the corresponding S_global factor
        self.p_vectors = np.empty_like(q_mat)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.S_global[j] * q_mat[:, j]

        # ---------------- Local Encoding Setup ----------------
        # Simulate PCA eigenvalues for local encoding for each of the 80 components
        self.lambda_local = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # shape: (80,)
        Q1_local = np.percentile(self.lambda_local, 25)
        Q3_local = np.percentile(self.lambda_local, 75)
        IQR_local = Q3_local - Q1_local if Q3_local - Q1_local != 0 else 1
        # Compute robust scaling factors for local encoding
        self.alpha = (self.lambda_local - Q1_local) / IQR_local  

        # ---------------- Entanglement Setup ----------------
        # Compute covariance-like measure between non-adjacent qubit pairs using global eigenvalues
        cov_list = []
        pair_indices = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent pairs (including cyclic adjacent: qubit 0 and n_qubits-1)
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
            IQR_cov = Q3_cov - Q1_cov if Q3_cov - Q1_cov != 0 else 1
            self.T_fixed = median_cov + self.k_fixed * IQR_cov
        else:
            self.T_fixed = 0

        # Determine extra entanglement pairs: non-adjacent pairs with cov > T_fixed
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_array):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Global–Intermediate Local Map with IQR-Robust Entanglement.

        The circuit is executed in four stages:
          1. Global Encoding: For each qubit j, apply an R_y gate with angle
                 π * <p_j, x> * S_global(j),
             where p_j is the fixed projection vector and S_global(j) is the robust scaling factor.

          2. Intermediate Local Encoding: Partition x into 10 segments (8 features per qubit). On each qubit j,
             apply, for each local feature (global index i = 8*j + k), an R_z rotation with angle
                 (π/2) * α_i * x_i.

          3. Entanglement: Apply a standard cyclic ring of CZ gates connecting neighboring qubits, then
             add additional CZ gates for non-adjacent pairs (j, l) for which the covariance-like measure
                 1 - |λ_global(j) - λ_global(l)| exceeds T_fixed.

          4. Final Local Encoding: For each qubit j, for each local feature (global index i = 8*j + k), apply an
             R_y rotation with angle π * α_i * x_i.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Stage 1: Global Encoding
        for j in range(self.n_qubits):
            projection = float(np.dot(self.p_vectors[:, j], x))
            # Apply R_y rotation on qubit j with angle scaled by S_global(j)
            qml.RY(phi=np.pi * projection, wires=[j])

        # Stage 2: Intermediate Local Encoding (R_z rotations only)
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi=(np.pi / 2) * self.alpha[idx] * feature_val, wires=[j])

        # Stage 3: Entanglement
        # Standard cyclic ring of CZ gates
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        # Additional CZ gates for robust entanglement
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])

        # Stage 4: Final Local Encoding (R_y rotations only)
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RY(phi=np.pi * self.alpha[idx] * feature_val, wires=[j])
