import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveInterleavedGlobalPartialLocalMap(BaseFeatureMap):
    """
    Adaptive Interleaved Global-Partial Local Map with Hybrid Robust Scaling

    This feature map encodes an 80-dimensional PCA-reduced input in four sequential stages:

    Stage 1 – Global Encoding:
      For each qubit j, a fixed projection vector p_j is used to compute the inner product <p_j, x>.
      An R_y rotation is applied with angle:
          π * <p_j, x> * S_global(j),
      where the robust scaling factor S_global(j) is computed as
          S_global(j) = (λ_global[j] - median(λ_global)) / (w * IQR(λ_global) + (1-w) * MAD(λ_global) + ε),
      with λ_global simulated here (using e.g. a linear spacing for 10 qubits), w a fixed weight (default 0.5), and ε a small constant.

    Stage 2 – Partial Local Encoding:
      The 80-dimensional input is split into 10 segments of 8 features each. For each qubit j, a partial local encoding
      is applied by performing an R_z rotation for each feature in its segment with angle:
          (π/2) * α_i * x_i,
      where the local scaling factor α_i is computed as
          α_i = (λ_local[i] - median(λ_local)) / (w * IQR(λ_local) + (1-w) * MAD(λ_local) + ε),
      with λ_local simulated over 80 features.

    Stage 3 – Entanglement:
      An entanglement operator U_ent is applied, consisting of a standard cyclic CZ ring plus additional CZ gates
      connecting non-adjacent qubit pairs (j, l) for which the covariance-like measure
          cov(j,l) = 1 - |λ_global[j] - λ_global[l]|,
      exceeds a robust threshold T_fixed defined as
          T_fixed = median(cov) + k_adapt * IQR(cov),
      where k_adapt is a preset multiplier (default 1.0).

    Stage 4 – Final Unified Local Encoding:
      Finally, the remaining local details are encoded via a composite rotation on each qubit. For each feature in
      the corresponding segment (global index i), the following sequential rotations are applied:
          R_z((π/2) * α_i * x_i) followed by R_y(π * α_i * x_i).

    The overall feature map is constructed as:
        Φ(x) = U_local-final(x) · U_ent(x) · U_local-partial(x) · U_global(x) |0⟩^(⊗10),
    where all scaling parameters are computed offline using robust statistics (IQR and MAD) with a weight w to balance
    the two measures.

    All parameters (projection vectors, scaling factors, and entanglement thresholds) are fixed and non-trainable.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, w: float = 0.5, k_adapt: float = 1.0) -> None:
        """Initialize the Adaptive Interleaved Global-Partial Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (suitable for a 10-qubit simulator).
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
            w (float): Weight balancing IQR and MAD in robust scaling. Default is 0.5.
            k_adapt (float): Multiplier for IQR in the fixed entanglement threshold. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_local = n_local
        self.random_seed = random_seed
        self.w = w
        self.k_adapt = k_adapt
        self.epsilon = 1e-6

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80.")

        # ---- Stage 1: Global Encoding Setup ----
        # Simulate PCA eigenvalues for global encoding (one value per qubit)
        self.lambda_global = np.linspace(1.0, 0.2, num=self.n_qubits)  # shape: (10, )
        median_global = np.median(self.lambda_global)
        Q1_global = np.percentile(self.lambda_global, 25)
        Q3_global = np.percentile(self.lambda_global, 75)
        IQR_global = Q3_global - Q1_global
        MAD_global = np.median(np.abs(self.lambda_global - median_global))
        self.S_global = (self.lambda_global - median_global) / (self.w * IQR_global + (1 - self.w) * MAD_global + self.epsilon)

        # Generate fixed projection vectors p_j for global encoding
        rng = np.random.default_rng(self.random_seed)
        random_matrix_global = rng.normal(size=(80, self.n_qubits))
        q_global, _ = np.linalg.qr(random_matrix_global)  # shape: (80, n_qubits)
        self.p_vectors = np.empty_like(q_global)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.S_global[j] * q_global[:, j]

        # ---- Stage 2 & 4: Local Encoding Setup ----
        # Simulate PCA eigenvalues for local encoding (one per feature, 80 values)
        self.lambda_local = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # shape: (80,)
        median_local = np.median(self.lambda_local)
        Q1_local = np.percentile(self.lambda_local, 25)
        Q3_local = np.percentile(self.lambda_local, 75)
        IQR_local = Q3_local - Q1_local
        MAD_local = np.median(np.abs(self.lambda_local - median_local))
        self.alpha = (self.lambda_local - median_local) / (self.w * IQR_local + (1 - self.w) * MAD_local + self.epsilon)

        # ---- Stage 3: Entanglement Setup ----
        # Compute covariance-like measure between non-adjacent qubit pairs based on global eigenvalues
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
            IQR_cov = Q3_cov - Q1_cov
            self.T_fixed = median_cov + self.k_adapt * IQR_cov
        else:
            self.T_fixed = 0

        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_array):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Interleaved Global-Partial Local Map with Hybrid Robust Scaling.

        The circuit is executed in four stages:
          Stage 1 – Global Encoding:
            For each qubit j, apply an R_y rotation with angle
              π * <p_j, x> * S_global(j).

          Stage 2 – Partial Local Encoding:
            For each qubit j and each feature in its assigned block (global index i = 8*j + k), apply an R_z rotation
              with angle (π/2) * α_i * x_i.

          Stage 3 – Entanglement:
            Apply a standard cyclic CZ ring, and add extra CZ gates for non-adjacent qubit pairs where
              1 - |λ_global[j] - λ_global[l]| > T_fixed.

          Stage 4 – Final Unified Local Encoding:
            For each qubit j and each feature in its block (global index i = 8*j + k), apply a composite rotation:
              first an R_z with angle (π/2) * α_i * x_i, then an R_y with angle π * α_i * x_i.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Stage 1: Global Encoding
        for j in range(self.n_qubits):
            proj = float(np.dot(self.p_vectors[:, j], x))
            qml.RY(phi=np.pi * proj, wires=[j])

        # Stage 2: Partial Local Encoding (R_z rotations only)
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi=(np.pi / 2) * self.alpha[idx] * feature_val, wires=[j])

        # Stage 3: Entanglement
        # Apply standard cyclic ring of CZ gates
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        # Apply additional CZ gates for non-adjacent qubit pairs
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])

        # Stage 4: Final Unified Local Encoding (Composite R_z then R_y)
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi=(np.pi / 2) * self.alpha[idx] * feature_val, wires=[j])
                qml.RY(phi=np.pi * self.alpha[idx] * feature_val, wires=[j])
