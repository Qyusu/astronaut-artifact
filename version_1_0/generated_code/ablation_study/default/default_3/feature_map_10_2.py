import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UnifiedGlobalLocalMapWithAdaptiveThreshold(BaseFeatureMap):
    """
    Unified Global-Local Map with Adaptive Threshold and Weighted Hybrid Robust Scaling

    This feature map processes an 80-dimensional PCA-reduced input in three sequential phases:

    Phase 1 – Global Encoding:
      Each qubit j is globally encoded by applying an R_y rotation with an angle given by
        π * <p_j, x> * S_global(j),
      where <p_j, x> is the inner product between a fixed projection vector p_j and the input x, and
        S_global(j) = (λ_global[j] - median(λ_global)) / (MAD(λ_global) + ε),
      where λ_global is simulated as a set of 10 eigenvalues, median(λ_global) is their median, MAD(λ_global) is the median
      absolute deviation, and ε is a small constant for numerical stability.

    Phase 2 – Entanglement:
      An entanglement operator U_ent is applied. It consists of a standard cyclic ring of CZ gates (nearest-neighbor
      entanglement) followed by additional CZ gates connecting qubit pairs (j, l) for which a covariance-like measure
        cov(j,l) = 1 - |λ_global[j] - λ_global[l]|,
      exceeds a fixed threshold T_fixed defined as
        T_fixed = median(cov) + k_fixed * IQR(cov),
      where k_fixed is a preset multiplier (determined via historical data or cross validation).

    Phase 3 – Unified Local Encoding:
      The 80-dimensional input is partitioned into 10 groups of 8 features each. For each qubit j, a composite local rotation
      is applied: for each feature in its assigned block (with global index i = 8*j + k), an R_z rotation with angle
        (π/2) * δ_i * x_i
      is applied immediately followed by an R_y rotation with angle
        π * δ_i * x_i,
      where δ_i = (λ_local[i] - median(λ_local)) / (MAD(λ_local) + ε), with λ_local simulated as 80 eigenvalues.

    Overall, the feature map is defined as:
      Φ(x) = U_local(x) · U_ent(x) · U_global(x) |0⟩^(⊗10),
    with all scaling parameters computed via robust statistics using MAD for normalization.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, k_fixed: float = 1.0) -> None:
        """Initialize the Unified Global-Local Map with Adaptive Threshold and Weighted Hybrid Robust Scaling.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (for a 10-qubit simulator).
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
            k_fixed (float): Multiplier for IQR in the fixed entanglement threshold. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_local = n_local
        self.random_seed = random_seed
        self.k_fixed = k_fixed
        self.epsilon = 1e-6  

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80.")

        # -------- Phase 1: Global Encoding Setup --------
        # Simulate PCA eigenvalues for global encoding (one value per qubit)
        self.lambda_global = np.linspace(1.0, 0.2, num=self.n_qubits)  # e.g., 10 values from 1.0 to 0.2
        median_global = np.median(self.lambda_global)
        # Compute MAD for global eigenvalues
        MAD_global = np.median(np.abs(self.lambda_global - median_global))
        # Robust scaling factor for global encoding
        self.S_global = (self.lambda_global - median_global) / (MAD_global + self.epsilon)

        # Generate fixed projection vectors p_j for global encoding using QR decomposition
        rng = np.random.default_rng(self.random_seed)
        random_matrix_global = rng.normal(size=(80, self.n_qubits))
        q_global, _ = np.linalg.qr(random_matrix_global)  # q_global has shape (80, n_qubits)
        self.p_vectors = np.empty_like(q_global)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.S_global[j] * q_global[:, j]

        # -------- Phase 2: Entanglement Setup --------
        # Compute covariance-like measure between non-adjacent qubit pairs based on global eigenvalues
        cov_list = []
        pair_indices = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent pairs (including cyclic adjacent: qubit 0 and qubit n_qubits - 1)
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
            self.T_fixed = median_cov + self.k_fixed * IQR_cov
        else:
            self.T_fixed = 0

        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_array):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

        # -------- Phase 3: Unified Local Encoding Setup --------
        # Simulate PCA eigenvalues for local encoding (one per feature; 80 values total)
        self.lambda_local = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)
        median_local = np.median(self.lambda_local)
        # Compute MAD for local eigenvalues
        MAD_local = np.median(np.abs(self.lambda_local - median_local))
        self.alpha = (self.lambda_local - median_local) / (MAD_local + self.epsilon)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Unified Global-Local Map with Adaptive Threshold and
        Weighted Hybrid Robust Scaling.

        The circuit is implemented in three phases:

          Phase 1 – Global Encoding:
            For each qubit j, compute the inner product <p_j, x> and apply an R_y rotation with angle
              φ_global = π * <p_j, x> * S_global(j).

          Phase 2 – Entanglement:
            Apply a standard cyclic ring of CZ gates connecting neighboring qubits. Then, for each non-adjacent
            qubit pair (j, l) with cov(j,l) > T_fixed, apply an additional CZ gate.

          Phase 3 – Unified Local Encoding:
            Partition the 80-dimensional input into 10 groups of 8 features. For each qubit j and for each feature
            in its group (global index i = 8*j + k), apply a composite rotation: first an R_z rotation with angle
              φ_Rz = (π/2) * α_i * x_i, followed by an R_y rotation with angle
              φ_Ry = π * α_i * x_i.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            projection = float(np.dot(self.p_vectors[:, j], x))
            qml.RY(phi = np.pi * projection, wires=[j])

        # Phase 2: Entanglement
        # Apply the standard cyclic CZ ring
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        # Apply additional CZ gates for non-adjacent pairs based on the adaptive threshold
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])

        # Phase 3: Unified Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi = (np.pi / 2) * self.alpha[idx] * feature_val, wires=[j])
                qml.RY(phi = np.pi * self.alpha[idx] * feature_val, wires=[j])
