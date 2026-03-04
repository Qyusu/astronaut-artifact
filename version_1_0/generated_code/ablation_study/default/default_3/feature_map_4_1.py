import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class NormalizedGlobalLocalMap(BaseFeatureMap):
    """Normalized Global-Local Map with Fixed Threshold Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input in two stages:
      1. Global Encoding:
         Each of the 10 qubits is globally encoded using a fixed projection vector p_j. These vectors are derived
         from PCA eigenvectors and weighted by continuously normalized eigenvalues. The inner product <p_j, x>
         is computed for each qubit j, and an R_y rotation with angle π·<p_j, x> is applied.

      2. Local Encoding:
         The input is partitioned into 10 disjoint segments (8 features per qubit). For each feature i in the
         segment, local encoding is performed by applying an R_z rotation with angle (π/2)·γ_i·x_i followed by
         an R_y rotation with angle π·γ_i·x_i, where γ_i is the continuously normalized PCA eigenvalue for the i-th
         component.

      3. Entanglement:
         An entanglement layer is applied that first connects nearest neighbors in a cyclic ring using CZ gates.
         Additional non-adjacent CZ connections are then incorporated based on a fixed covariance threshold computed
         from the global encoding eigenvalues.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, threshold: float = 0.8) -> None:
        """Initialize the Normalized Global-Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10, matching the 10-qubit simulator.
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility in generating fixed non-trainable parameters. Default is 42.
            threshold (float): Fixed threshold for determining extra entanglement links based on PCA covariance.
                             Default is 0.8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.random_seed: int = random_seed
        self.threshold: float = threshold

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80 to match the input dimension.")

        # Global encoding parameters: For each qubit, use a fixed projection vector p_j = (normalized eigenvalue) * v_j
        # Generate normalized eigenvalues for global encoding (one per qubit) - descending from 1.0 to 0.1
        self.global_eig: np.ndarray = np.linspace(1.0, 0.1, num=self.n_qubits)  # Shape: (n_qubits,)

        # Local scaling factors for encoding each PCA component (80 components) using continuous normalization
        self.gamma: np.ndarray = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # Shape: (80,)

        # Generate an orthonormal basis for global projection vectors for the 10 qubits
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q, _ = np.linalg.qr(random_matrix)  # q has shape (80, n_qubits), with orthonormal columns
        
        # Weight each column by the corresponding global eigenvalue to obtain p_j
        self.p_vectors: np.ndarray = np.empty_like(q)  # Shape: (80, n_qubits)
        for j in range(self.n_qubits):
            self.p_vectors[:, j] = self.global_eig[j] * q[:, j]

        # Fixed Entanglement Calibration:
        # Determine additional (non-adjacent) entanglement links based on a covariance metric computed from the global eigenvalues.
        # Here, we define a simple measure: cov(j, l) = 1 - |global_eig[j] - global_eig[l]|.
        # Pairs (j, l) with cov(j, l) > threshold and not already connected by ring entanglement will be selected.
        extra_pairs = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent qubit pairs (including the cyclic connection between 0 and n_qubits-1)
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                cov_value = 1.0 - abs(self.global_eig[j] - self.global_eig[l])
                if cov_value > self.threshold:
                    extra_pairs.append((j, l))
        self.extra_entanglements = extra_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Normalized Global-Local Map with Fixed Threshold Entanglement.
        
        The encoding process is as follows:
          1. Global Encoding: For each qubit j, compute the inner product <p_j, x> and apply an R_y rotation
             with angle π * <p_j, x>.
          2. Local Encoding: Divide x into 10 segments of 8 features each. For qubit j and its k-th feature (index = 8*j + k),
             apply an R_z rotation with angle (π/2) * γ_i * x_i followed by an R_y rotation with angle π * γ_i * x_i.
          3. Entanglement: Apply a standard ring of CZ gates connecting adjacent qubits (cyclic), then add extra CZ gates
             for qubit pairs in the pre-determined extra entanglement set.
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Global Encoding
        for j in range(self.n_qubits):
            # Compute inner product between the fixed projection vector p_j and the input x
            proj = float(np.dot(self.p_vectors[:, j], x))
            qml.RY(phi=np.pi * proj, wires=[j])

        # Local Encoding: Partition x into 10 segments (8 features per qubit)
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_value = float(x[idx])
                # Apply R_z rotation with angle = (π/2) * γ_i * x_i
                qml.RZ(phi=(np.pi / 2) * self.gamma[idx] * feature_value, wires=[j])
                # Apply R_y rotation with angle = π * γ_i * x_i
                qml.RY(phi=np.pi * self.gamma[idx] * feature_value, wires=[j])

        # Entanglement Layer
        # Standard ring entanglement: connect each qubit to its nearest neighbor (cyclic)
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])
        
        # Additional non-adjacent entanglement based on fixed threshold
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])
