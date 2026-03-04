import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PhaseSeparatedGlobalLocalMap(BaseFeatureMap):
    """Phase-Separated Global then Local Map with Structured Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input in three sequential phases:
      1. Global Encoding: Each qubit j is rotated via an R_y gate with angle π·<v_j, x>, where v_j is a fixed
         projection vector derived from PCA and weighted by normalized eigenvalues.
      2. Entanglement: A fixed entanglement layer is applied that first connects all qubits in a cyclic ring using
         CZ gates and then supplements these with additional non-adjacent CZ connections. These extra connections
         are determined by thresholding the covariance (computed from the normalized global eigenvalues) of the
         projection vectors.
      3. Local Encoding: The input x is partitioned into 10 segments of 8 features each. For each qubit j, the
         corresponding segment is encoded by applying sequential rotations: first an R_z gate with angle (π/2)·γ_i·x_i,
         followed by an R_y gate with angle π·γ_i·x_i, where γ_i is a normalized scaling factor for the i-th PCA component.

    The overall circuit is given by:
      Φ(x) = U_local(x) · U_ent · [⊗_{j=1}^{10} R_y(π·<v_j, x>)] |0⟩^(⊗10).

    All parameters are fixed and non-trainable, ensuring a linear and low-depth encoding suitable for NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, n_local: int = 8, random_seed: int = 42, threshold: float = 0.8) -> None:
        """Initialize the Phase-Separated Global then Local Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10, matching the 10-qubit simulator.
            n_local (int): Number of local features per qubit. Must satisfy n_qubits * n_local == 80. Default is 8.
            random_seed (int): Seed for reproducibility in generating fixed non-trainable parameters. Default is 42.
            threshold (float): Fixed threshold used to select extra non-adjacent entanglement links based on PCA covariance.
                               Default is 0.8.
        """
        # Initialize the base feature map
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_local: int = n_local
        self.random_seed: int = random_seed
        self.threshold: float = threshold

        if self.n_qubits * self.n_local != 80:
            raise ValueError("The product of n_qubits and n_local must equal 80 to match the input dimension.")

        # Global Encoding Parameters
        # Generate normalized eigenvalues for global encoding (one per qubit), descending from 1.0 to 0.1
        self.global_eig: np.ndarray = np.linspace(1.0, 0.1, num=self.n_qubits)  # Shape: (n_qubits,)

        # Generate fixed projection vectors v_j for global encoding.
        # Create a random matrix of shape (80, n_qubits) and orthonormalize its columns via QR decomposition.
        rng = np.random.default_rng(self.random_seed)
        random_matrix = rng.normal(size=(80, self.n_qubits))
        q, _ = np.linalg.qr(random_matrix)  # q has shape (80, n_qubits) with orthonormal columns

        # Weight each projection vector by the corresponding normalized eigenvalue
        self.vectors: np.ndarray = np.empty_like(q)  # Shape: (80, n_qubits)
        for j in range(self.n_qubits):
            self.vectors[:, j] = self.global_eig[j] * q[:, j]

        # Local Encoding Parameters
        # Define normalized scaling factors γ for each PCA component (80 components) for local encoding
        self.gamma: np.ndarray = np.linspace(1.0, 0.1, num=self.n_qubits * self.n_local)  # Shape: (80,)

        # Fixed Entanglement Calibration
        # Determine extra entanglement connections based on a simple covariance metric of the global eigenvalues.
        # Here, we define a covariance-like measure between qubits j and l as:
        #     cov(j,l) = 1 - |global_eig[j] - global_eig[l]|
        # Pairs with cov(j,l) > threshold (and not adjacent in the ring) will be connected.
        extra_pairs = []
        for j in range(self.n_qubits):
            for l in range(j + 1, self.n_qubits):
                # Exclude adjacent pairs (including the cyclic connection between 0 and n_qubits-1)
                if (l - j == 1) or (j == 0 and l == self.n_qubits - 1):
                    continue
                cov_value = 1.0 - abs(self.global_eig[j] - self.global_eig[l])
                if cov_value > self.threshold:
                    extra_pairs.append((j, l))
        self.extra_entanglements = extra_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Phase-Separated Global then Local Map with Structured Entanglement.
        
        The circuit applies the following phases in order:
          1. Global Encoding: For each qubit j, apply an R_y gate with angle π·<v_j, x>, where <v_j, x>
             is the inner product between the fixed projection vector v_j and the input x.
          2. Entanglement: Apply a ring entanglement layer by connecting each qubit to its neighbor in a cyclic manner
             using CZ gates, then add extra CZ gates for non-adjacent qubit pairs as determined by the calibrated threshold.
          3. Local Encoding: Partition the input x into 10 segments (8 features per qubit). For each qubit j and each
             feature k (with global index i = 8*j + k), apply an R_z rotation with angle (π/2)·γ_i·x_i followed by an
             R_y rotation with angle π·γ_i·x_i.
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Phase 1: Global Encoding
        for j in range(self.n_qubits):
            # Compute the inner product <v_j, x>
            projection = float(np.dot(self.vectors[:, j], x))
            # Apply global R_y rotation with angle π * projection on qubit j
            qml.RY(phi=np.pi * projection, wires=[j])

        # Phase 2: Entanglement
        # Standard ring entanglement: connect each qubit to its nearest neighbor (cyclic)
        for j in range(self.n_qubits):
            next_q = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_q])

        # Additional fixed entanglement links based on the preset covariance threshold
        for (j, l) in self.extra_entanglements:
            qml.CZ(wires=[j, l])

        # Phase 3: Local Encoding
        # Partition x into 10 segments of 8 features each and apply sequential rotations on the corresponding qubit
        for j in range(self.n_qubits):
            for k in range(self.n_local):
                idx = j * self.n_local + k
                feature_value = float(x[idx])
                # Apply R_z rotation with angle (π/2) * γ_i * x_i on qubit j
                qml.RZ(phi=(np.pi / 2) * self.gamma[idx] * feature_value, wires=[j])
                # Apply R_y rotation with angle π * γ_i * x_i on qubit j
                qml.RY(phi=np.pi * self.gamma[idx] * feature_value, wires=[j])
