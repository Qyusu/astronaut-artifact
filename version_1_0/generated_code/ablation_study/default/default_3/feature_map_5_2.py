import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveGlobalLocalMap(BaseFeatureMap):
    """Adaptive Global-Local Map with Composite Encoding and Dynamic Entanglement feature map.

    This feature map implements a two-stage linear encoding on each qubit followed by a dynamic entanglement layer.

    The encoding stages are:
      1. Global Encoding:
         Each qubit j is rotated by an R_y gate with an angle given by
           π * <v_j, x> * g(λ_j),
         where v_j is a fixed projection vector (derived via PCA) and g(λ_j) = (λ_j - min(λ))/(max(λ)-min(λ)) is a linear scaling
         function computed from the normalized PCA eigenvalues λ_j.
      2. Local Encoding:
         The 80-dimensional input is partitioned into 10 segments (8 features per qubit). On each qubit j, the local encoding
         is performed by sequentially applying, for each feature (global index i = 8*j + k), 
           R_z((π/2) * δ_i * x_i) followed by R_y(π * δ_i * x_i),
         where δ_i are fixed, continuously normalized scaling factors for the i-th PCA component.

    Dynamic Entanglement:
      After encoding, an entanglement operator U_ent is applied. It consists of:
        - A standard cyclic ring of CZ gates (connecting each qubit to its nearest neighbor), and
        - Additional CZ gates between non-adjacent qubits. These extra links are added if a covariance-like measure
          between the global eigenvalues, defined as cov(j,l) = 1 - |λ_j - λ_l|, exceeds a dynamic threshold
          T_dyn computed as
              T_dyn = α_noise * (μ_cov + σ_cov),
          where μ_cov and σ_cov are the mean and standard deviation of covariances (among non-adjacent qubit pairs)
          and α_noise is a device-specific calibration constant.

    Overall, the circuit is constructed as
       Φ(x) = U_ent(x) [ ⊗_{j=1}^{10} ( U_local^(j)(x) U_global^(j)(x) ) ] |0⟩^(⊗10),
    with all parameters fixed and non-trainable.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, alpha_noise: float = 1.0) -> None:
        """Initialize the Adaptive Global-Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_local (int): Number of local features per qubit (n_qubits * n_local must equal 80). Default is 8.
            random_seed (int): Seed for random parameter initialization. Default is 42.
            alpha_noise (float): Calibration constant for the dynamic entanglement threshold. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.random_seed: int = random_seed
        self.alpha_noise: float = alpha_noise

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80.")

        # Global Encoding Setup
        # Simulate PCA eigenvalues for global encoding (λ_j) in the range [0.3, 1.0] for each qubit j
        self.lambda_vals: np.ndarray = np.linspace(0.3, 1.0, num=self.n_qubits)  # shape: (n_qubits,)
        lambda_min = self.lambda_vals.min()
        lambda_max = self.lambda_vals.max()
        # Compute scaling function g(λ_j) via min-max normalization
        self.g_factors: np.ndarray = (self.lambda_vals - lambda_min) / (lambda_max - lambda_min)

        # Generate fixed projection vectors v_j for global encoding
        # Create a random matrix of shape (80, n_qubits) and orthonormalize its columns using QR decomposition
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q_mat, _ = np.linalg.qr(random_matrix)  # shape: (80, n_qubits)
        # Weight each projection vector by g(λ_j) to form p_j
        self.proj_vectors: np.ndarray = np.empty_like(q_mat)
        for j in range(self.n_qubits):
            self.proj_vectors[:, j] = self.g_factors[j] * q_mat[:, j]

        # Local Encoding Setup
        # Define linear scaling factors δ_i for the 80 PCA components (for local encoding)
        self.delta: np.ndarray = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # shape: (80,)

        # Dynamic Entanglement Setup
        # Compute a covariance-like measure for non-adjacent qubit pairs: cov(j,l) = 1 - |λ_j - λ_l|
        cov_values = []
        pair_indices = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent pairs (including cyclic adjacent: between qubit 0 and n_qubits-1)
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                cov_val = 1.0 - abs(self.lambda_vals[j] - self.lambda_vals[l])
                cov_values.append(cov_val)
                pair_indices.append((j, l))
        if cov_values:
            mu_cov = np.mean(cov_values)
            sigma_cov = np.std(cov_values)
        else:
            mu_cov = 0.0
            sigma_cov = 0.0
        # Compute dynamic threshold T_dyn = α_noise * (μ_cov + σ_cov)
        self.T_dyn: float = self.alpha_noise * (mu_cov + sigma_cov)

        # Determine extra entanglement pairs: non-adjacent pairs with covariance greater than T_dyn
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_values):
            if cov_val > self.T_dyn:
                self.extra_entanglements.append((j, l))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Global-Local Map with Composite Encoding and Dynamic Entanglement.

        The circuit is executed in three phases:
          1. Global Encoding: For each qubit j, apply an R_y rotation with angle
                π * <p_j, x>,
             where p_j is the projection vector (incorporating g(λ_j)).
          2. Local Encoding: Partition x into 10 segments (8 features each). For qubit j and each feature with
             global index i = 8*j + k, apply sequential rotations:
                R_z((π/2) * δ_i * x_i) followed by R_y(π * δ_i * x_i).
          3. Dynamic Entanglement: Apply a standard CZ ring (connecting each qubit to its cyclic neighbor),
             then apply additional CZ gates for all extra entanglement pairs determined by the dynamic threshold T_dyn.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            projection = float(np.dot(self.proj_vectors[:, j], x))
            qml.RY(phi=np.pi * projection, wires=[j])

        # Phase 2: Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_val = float(x[idx])
                qml.RZ(phi=(np.pi / 2) * self.delta[idx] * feature_val, wires=[j])
                qml.RY(phi=np.pi * self.delta[idx] * feature_val, wires=[j])

        # Phase 3: Dynamic Entanglement
        # Apply standard ring entanglement (cyclic nearest-neighbor CZ gates)
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        # Apply additional CZ gates for extra entanglement pairs
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])
