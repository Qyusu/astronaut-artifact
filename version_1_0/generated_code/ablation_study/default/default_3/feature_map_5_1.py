import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicIntegratedGlobalLocalMap(BaseFeatureMap):
    """Dynamic Integrated Global-Local Map with Adaptive Entanglement feature map.

    This feature map processes an 80-dimensional input in three stages:
      1. Global Encoding:
         Each qubit j is rotated using an R_y gate with an angle given by
             π * <p_j, x> * f(λ_j),
         where p_j is a fixed projection vector derived from PCA and f(λ_j) = (λ_j - min(λ))/(max(λ)-min(λ)) is a
         linear scaling function computed from the normalized PCA eigenvalue λ_j.

      2. Local Encoding:
         The input is segmented into 10 groups of 8 features (one segment per qubit). For each qubit, the corresponding
         local features are encoded sequentially using an R_z rotation (angle = (π/2)·γ_i·x_i) followed by an
         R_y rotation (angle = π·γ_i·x_i), where γ_i are continuously normalized scaling factors (derived from PCA
         eigenvalues) for the i-th component.

      3. Adaptive Entanglement:
         An entanglement layer is applied that first establishes a standard nearest-neighbor CZ ring and then
         supplements this with additional CZ gates connecting qubit pairs whose covariance exceeds a dynamic
         threshold T_dyn. The threshold is computed as:
           T_dyn = μ_cov + c_noise * σ_cov,
         where μ_cov and σ_cov are the mean and standard deviation of a covariance-like measure computed from the
         global eigenvalues, and c_noise is a device-specific calibration constant.

    All parameters are fixed and non-trainable, ensuring a low-depth, linear encoding optimized for NISQ hardware.
    """
    
    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, c_noise: float = 0.5) -> None:
        """Initialize the Dynamic Integrated Global-Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10, suitable for a 10-qubit simulator.
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility. Default is 42.
            c_noise (float): Hardware calibration constant to adjust the adaptive entanglement threshold. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.random_seed: int = random_seed
        self.c_noise: float = c_noise

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80 to match the input dimension.")

        # Global Encoding Setup
        # Simulate PCA eigenvalues for the global encoding (one per qubit), e.g., values between 0.2 and 1.0
        self.eig_vals: np.ndarray = np.linspace(0.2, 1.0, num=self.n_qubits)  # Shape: (n_qubits,)
        self.min_eig: float = float(np.min(self.eig_vals))
        self.max_eig: float = float(np.max(self.eig_vals))
        # Compute scaling function f(lambda) = (lambda - min)/(max - min) for each eigenvalue
        self.global_scaling: np.ndarray = (self.eig_vals - self.min_eig) / (self.max_eig - self.min_eig)  # Shape: (n_qubits,)

        # Generate fixed projection vectors for global encoding
        # Create a random matrix of shape (80, n_qubits) and perform QR decomposition for orthonormal columns
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q_mat, _ = np.linalg.qr(random_matrix)  # q_mat has shape (80, n_qubits)
        
        # Weight each projection vector by the corresponding scaling factor f(lambda_j)
        self.p_vectors: np.ndarray = np.empty_like(q_mat)  # Shape: (80, n_qubits)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.global_scaling[j] * q_mat[:, j]

        # Local Encoding Setup
        # Define continuously normalized scaling factors γ for each of the 80 PCA components
        self.gamma: np.ndarray = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # Shape: (80,)

        # Adaptive Entanglement Setup
        # Compute a covariance-like measure between global eigenvalues for non-adjacent qubit pairs
        # Define cov(j,l) = 1 - |eig_vals[j] - eig_vals[l]|
        cov_values = []
        pair_indices = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent qubit pairs (including cyclic adjacent, i.e., between qubit 0 and n_qubits-1)
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                cov_val = 1.0 - abs(self.eig_vals[j] - self.eig_vals[l])
                cov_values.append(cov_val)
                pair_indices.append((j, l))

        if cov_values:
            mu_cov = np.mean(cov_values)
            sigma_cov = np.std(cov_values)
        else:
            mu_cov = 0.0
            sigma_cov = 0.0

        # Compute the dynamic threshold T_dyn = μ_cov + c_noise * σ_cov
        self.T_dyn: float = mu_cov + self.c_noise * sigma_cov

        # Select extra entanglement pairs: non-adjacent qubit pairs with covariance exceeding T_dyn
        self.extra_entanglements = []
        for (j, l), cov_val in zip(pair_indices, cov_values):
            if cov_val > self.T_dyn:
                self.extra_entanglements.append((j, l))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Integrated Global-Local Map with Adaptive Entanglement.

        The circuit is constructed in three phases:
          1. Global Encoding: For each qubit j, apply an R_y gate with angle π * <p_j, x>, where p_j is the fixed
             projection vector weighted by f(λ_j).
          2. Local Encoding: Partition x into 10 segments of 8 features each. For each qubit j and its kth feature (global
             index i = 8*j + k), apply an R_z rotation with angle (π/2) * γ_i * x_i, followed by an R_y rotation with
             angle π * γ_i * x_i.
          3. Adaptive Entanglement: First, apply a standard cyclic ring of CZ gates connecting adjacent qubits.
             Then, for every non-adjacent qubit pair (j,l) with covariance > T_dyn, apply an additional CZ gate.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            # Compute the inner product <p_j, x>
            projection: float = float(np.dot(self.p_vectors[:, j], x))
            # Apply R_y rotation with angle π * projection on qubit j
            qml.RY(phi=np.pi * projection, wires=[j])

        # Phase 2: Local Encoding
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_value: float = float(x[idx])
                # Apply R_z rotation with angle (π/2) * γ_i * x_i
                qml.RZ(phi=(np.pi / 2) * self.gamma[idx] * feature_value, wires=[j])
                # Apply R_y rotation with angle π * γ_i * x_i
                qml.RY(phi=np.pi * self.gamma[idx] * feature_value, wires=[j])

        # Phase 3: Adaptive Entanglement
        # Apply standard ring entanglement (cyclic nearest-neighbor CZ gates)
        for j in range(self.n_qubits):
            next_qubit: int = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Apply additional CZ gates for non-adjacent qubit pairs with covariance exceeding T_dyn
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])
