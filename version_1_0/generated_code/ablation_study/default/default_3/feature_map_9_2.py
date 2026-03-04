import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UnifiedGlobalLocalMapWithAdaptiveThreshold(BaseFeatureMap):
    """
    Unified Global-Local Map with Adaptive Threshold and Weighted Hybrid Robust Scaling

    This feature map encodes an 80-dimensional PCA-reduced input in three sequential phases:

    Phase 1 – Global Encoding:
      For each qubit j (j = 0,...,9), a fixed projection vector v_j is used to compute the inner product <v_j, x>.
      An R_y rotation is applied with angle:
          π * <v_j, x> * h(λ_global[j]),
      where the robust scaling function is defined as
          h(λ) = (λ - median(λ))/(w * IQR(λ) + (1-w) * MAD(λ) + ε),
      with λ_global simulated here for 10 qubits, w a fixed weight (default 0.5), and ε a small constant for numerical stability.

    Phase 2 – Entanglement:
      An entanglement operator U_ent is applied, which consists of a standard cyclic CZ ring, augmented by additional CZ gates
      connecting non-adjacent qubit pairs (j, l) that satisfy
          cov(j,l) = 1 - |λ_global[j] - λ_global[l]| > T_fixed,
      where the fixed threshold is computed as
          T_fixed = median(cov) + k_adapt * IQR(cov),
      with k_adapt (default 1.0) set to weight the IQR of the covariance distribution.

    Phase 3 – Unified Local Encoding:
      The 80-dimensional input is partitioned into 10 groups of 8 features each. For each qubit j, a composite local rotation
      is applied: for each feature in its group (global index i = 8*j + k), an R_z rotation with angle
          (π/2) * δ_i * x_i
      is immediately followed by an R_y rotation with angle
          π * δ_i * x_i,
      where the local scaling factor δ_i is computed by the same robust normalization method applied to 80 simulated local
      PCA eigenvalues.

    Overall, the feature map is defined as:
          Φ(x) = U_local(x) · U_ent(x) · U_global(x) |0⟩^(⊗10),
    with all parameters fixed and determined via robust statistics.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, w: float = 0.5, k_adapt: float = 1.0) -> None:
        """Initialize the Unified Global-Local Map with Adaptive Threshold and Weighted Hybrid Robust Scaling.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (for a 10-qubit simulator).
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
            w (float): Weight balancing IQR and MAD in robust scaling. Default is 0.5.
            k_adapt (float): Multiplier for IQR for the fixed entanglement threshold. Default is 1.0.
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

        # ---- Phase 1: Global Encoding Setup ----
        # Simulate PCA eigenvalues for global encoding (one per qubit)
        self.lambda_global = np.linspace(1.0, 0.2, num=self.n_qubits)  # shape: (10,)
        median_global = np.median(self.lambda_global)
        Q1_global = np.percentile(self.lambda_global, 25)
        Q3_global = np.percentile(self.lambda_global, 75)
        IQR_global = Q3_global - Q1_global if (Q3_global - Q1_global) != 0 else 1.0
        MAD_global = np.median(np.abs(self.lambda_global - median_global))
        # Compute robust scaling function for global encoding
        self.h_global = (self.lambda_global - median_global) / (self.w * IQR_global + (1 - self.w) * MAD_global + self.epsilon)

        # Generate fixed projection vectors v_j for global encoding
        rng = np.random.default_rng(self.random_seed)
        random_matrix_global = rng.normal(size=(80, self.n_qubits))
        q_global, _ = np.linalg.qr(random_matrix_global)  # shape: (80, n_qubits)
        self.p_vectors = np.empty_like(q_global)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.h_global[j] * q_global[:, j]

        # ---- Phase 2: Entanglement Setup ----
        # Compute covariance-like measures between non-adjacent qubit pairs based on global eigenvalues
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
            self.T_fixed = median_cov + self.k_adapt * IQR_cov
        else:
            self.T_fixed = 0
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_array):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

        # ---- Phase 3: Unified Local Encoding Setup ----
        # Simulate PCA eigenvalues for local encoding (one per feature, total 80 values)
        self.lambda_local = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # shape: (80,)
        median_local = np.median(self.lambda_local)
        Q1_local = np.percentile(self.lambda_local, 25)
        Q3_local = np.percentile(self.lambda_local, 75)
        IQR_local = Q3_local - Q1_local if (Q3_local - Q1_local) != 0 else 1.0
        MAD_local = np.median(np.abs(self.lambda_local - median_local))
        # Compute robust scaling factors for local encoding
        self.delta = (self.lambda_local - median_local) / (self.w * IQR_local + (1 - self.w) * MAD_local + self.epsilon)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Unified Global-Local Map with Adaptive Threshold and Weighted Hybrid Robust Scaling.

        The circuit is executed in three phases:

          Phase 1 – Global Encoding:
            For each qubit j, compute the inner product <v_j, x> and apply an R_y rotation with
              angle = π * <v_j, x> * h(λ_global[j]).

          Phase 2 – Entanglement:
            Apply a standard cyclic CZ ring connecting neighboring qubits, and then for each non-adjacent
            pair (j, l) with cov(j,l) > T_fixed, apply an additional CZ gate.

          Phase 3 – Unified Local Encoding:
            Partition the input x into 10 groups of 8 features. For each qubit j and each feature in its group (global index i = 8*j + k),
            apply a composite rotation: first an R_z rotation with angle = (π/2) * δ_i * x_i, followed by an R_y rotation with angle = π * δ_i * x_i.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            projection = float(np.dot(self.p_vectors[:, j], x))
            qml.RY(phi=np.pi * projection, wires=[j])

        # Phase 2: Entanglement
        # Apply the standard cyclic CZ ring
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
        # Apply additional CZ gates for non-adjacent qubit pairs based on the adaptive threshold
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])

        # Phase 3: Unified Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi=(np.pi / 2) * self.delta[idx] * feature_val, wires=[j])
                qml.RY(phi=np.pi * self.delta[idx] * feature_val, wires=[j])
