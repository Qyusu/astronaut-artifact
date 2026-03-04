import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class GlobalEntanglementThenUnifiedLocalMap(BaseFeatureMap):
    """
    Global-Entanglement-then-Unified Local Map with Tuned Entanglement

    This feature map processes an 80-dimensional PCA-reduced input in three sequential stages:

      1. Global Encoding:
         For each of the 10 qubits, a fixed projection vector v_j is used to compute the inner product <v_j, x>.
         An R_y rotation is then applied with an angle given by:
             π * <v_j, x> * S_global(j),
         where the robust scaling factor S_global(j) is computed via IQR-based min–max normalization of the global PCA eigenvalues
         as follows:
             S_global(j) = (λ_global[j] - Q1_global) / IQR_global.
         (Here, λ_global is simulated by 10 linearly spaced values.)

      2. Entanglement:
         After global encoding, an entanglement operator U_ent is applied. U_ent consists of a standard cyclic ring of CZ gates
         along with additional CZ gates between non-adjacent qubit pairs (j, l) for which the covariance-like measure
             cov(j,l) = 1 - |λ_global[j] - λ_global[l]|,
         exceeds a robust threshold T_fixed. The threshold is computed as
             T_fixed = median(cov) + k_fixed * IQR(cov),
         where k_fixed is a preset multiplier (default 1.0).

      3. Unified Local Encoding:
         The 80-dimensional input is partitioned into 10 segments of 8 features each. For each qubit, a composite local rotation
         is applied: for each feature (global index i = 8*j + k), an R_z rotation with angle
             (π/2) * δ_i * x_i
         is applied immediately followed by an R_y rotation with angle
             π * δ_i * x_i,
         where the robust local scaling factor δ_i is computed via min–max normalization using IQR statistics on simulated
         local PCA eigenvalues (80 values).

    The overall quantum feature map is given by:
        Φ(x) = U_local(x) · U_ent · U_global(x) |0⟩^(⊗10),
    with all parameters fixed and non-trainable.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, k_fixed: float = 1.0) -> None:
        """Initialize the Global-Entanglement-then-Unified Local Map feature map.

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
        self.epsilon = 1e-6  # Small constant for numerical stability

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80.")

        # -------- Global Encoding Setup --------
        # Simulate PCA eigenvalues for global encoding (one per qubit)
        self.lambda_global = np.linspace(1.0, 0.2, num=self.n_qubits)  # shape: (10,)
        Q1_global = np.percentile(self.lambda_global, 25)
        Q3_global = np.percentile(self.lambda_global, 75)
        IQR_global = Q3_global - Q1_global if (Q3_global - Q1_global) != 0 else 1.0
        # Compute robust scaling factors S_global for each qubit
        self.S_global = (self.lambda_global - Q1_global) / (IQR_global + self.epsilon)

        # Generate fixed projection vectors v_j for global encoding
        rng = np.random.default_rng(self.random_seed)
        random_matrix_global = rng.normal(size=(80, self.n_qubits))
        q_global, _ = np.linalg.qr(random_matrix_global)  # shape: (80, n_qubits)
        self.p_vectors = np.empty_like(q_global)
        for j in range(self.n_qubits):
            # Weight the projection vector by S_global[j]
            self.p_vectors[:, j] = self.S_global[j] * q_global[:, j]

        # -------- Entanglement Setup --------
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
            self.T_fixed = median_cov + self.k_fixed * IQR_cov
        else:
            self.T_fixed = 0

        # Determine extra entanglement pairs: non-adjacent pairs with covariance > T_fixed
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_array):
            if cov_val > self.T_fixed:
                self.extra_entanglements.append((j, l))

        # -------- Unified Local Encoding Setup --------
        # Simulate PCA eigenvalues for local encoding (one per feature; 80 values)
        self.lambda_local = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # shape: (80,)
        Q1_local = np.percentile(self.lambda_local, 25)
        Q3_local = np.percentile(self.lambda_local, 75)
        IQR_local = Q3_local - Q1_local if (Q3_local - Q1_local) != 0 else 1.0
        # Compute robust scaling factors for local encoding
        self.delta = (self.lambda_local - Q1_local) / (IQR_local + self.epsilon)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Unified Global-Local Map with MAD-Based Scaling and
        Calibrated Entanglement.

        The circuit is executed in three phases:
          1. Global Encoding: For each qubit j, an R_y rotation with angle
                 π * <v_j, x> * S_global(j)
             is applied, where <v_j, x> is the inner product computed with the fixed projection vector v_j.

          2. Entanglement: A standard cyclic CZ ring is applied, and additional CZ gates are added for non-adjacent
             qubit pairs (j, l) for which the covariance-like measure 1 - |λ_global[j] - λ_global[l]| exceeds T_fixed.

          3. Unified Local Encoding: The 80-dimensional input is partitioned into 10 segments of 8 features each.
             For each qubit j and each local feature (global index i = 8*j + k), sequential rotations are applied:
                 an R_z rotation with angle (π/2) * δ_i * x_i, followed immediately by an
                 R_y rotation with angle π * δ_i * x_i.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            projection = float(np.dot(self.p_vectors[:, j], x))
            qml.RY(phi=np.pi * projection, wires=[j])

        # Phase 2: Entanglement
        # Apply the standard cyclic ring of CZ gates
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        # Apply additional CZ gates based on calibrated entanglement criteria
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])

        # Phase 3: Unified Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                # Apply R_z rotation with angle (π/2) * δ_i * x_i
                qml.RZ(phi=(np.pi / 2) * self.delta[idx] * feature_val, wires=[j])
                # Apply R_y rotation with angle π * δ_i * x_i
                qml.RY(phi=np.pi * self.delta[idx] * feature_val, wires=[j])
