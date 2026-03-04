import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional helper functions can be defined below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Channel Global Projection with Dynamic Weighted Overlap and Optimized Calibration feature map.

    This feature map encodes an 80-dimensional input into a quantum circuit on 10 qubits using a dual-channel strategy.
    One channel employs a fixed 10x80 projection based on PCA explained variances, while the second channel uses a
    Walsh-Hadamard transform. For each qubit j, the two global contributions G^PCA_j and G^WH_j are combined as:

        ω * G^PCA_j + (1 - ω) * G^WH_j

    In addition, a dynamic overlapping clustering scheme computes a local term L_j from the input using a simple
    partitioning of features into overlapping clusters. The rotation angle on qubit j is given by:

        θ_j = 2π [ λ₁ * (ω * G^PCA_j + (1 - ω) * G^WH_j) + λ₂ * L_j ]

    The circuit consists of an initial layer of Hadamard gates, RY rotations encoding the angles, and a ring entanglement
    topology using Controlled-Z gates.

    Args:
        n_qubits (int): Number of qubits (for this design, use 10).
        total_features (int): Dimensionality of the input data (must be 80).
        lambda1 (float): Calibration constant for the combined global contribution (default: 1.0).
        lambda2 (float): Calibration constant for the local contribution (default: 1.0).
        omega (float): Weighting parameter between the PCA and Walsh-Hadamard channels (default: 0.5).
        explained_variances (np.ndarray, optional): 1D array of PCA explained variances with shape (80,).
            If not provided, a default linear spacing between 0.1 and 1.0 is used.
    """
    def __init__(self, n_qubits: int, total_features: int = 80, lambda1: float = 1.0, lambda2: float = 1.0,
                 omega: float = 0.5, explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.lambda1: float = lambda1
        self.lambda2: float = lambda2
        self.omega: float = omega

        if total_features != 80:
            raise ValueError(f"total_features must be 80 for this feature map, got {total_features}.")

        # Initialize explained variances; if not provided, use a linear spacing between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Compute individual scaling factors: α_i = p_i / (sum of all p_i)
        total_var: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_var

        # Create the PCA-based projection matrix F_PCA (shape: n_qubits x total_features).
        # For simplicity, we partition the 80 features into 10 non-overlapping groups; for qubit j, the group is
        # B(j) = {j*8, ..., (j+1)*8 - 1} and F_PCA[j,i] = α_i for i in B(j), 0 otherwise.
        self.F_PCA: np.ndarray = np.zeros((self.n_qubits, self.total_features))
        block_size: int = self.total_features // self.n_qubits  # should be 8
        for j in range(self.n_qubits):
            start_idx: int = j * block_size
            end_idx: int = (j + 1) * block_size
            self.F_PCA[j, start_idx:end_idx] = self.alpha[start_idx:end_idx]

        # Create the Walsh-Hadamard based projection matrix F_WH (shape: n_qubits x total_features).
        # For each qubit j, we use a Walsh-Hadamard transform on the corresponding block B(j).
        # We generate an 8x8 Hadamard matrix (using Sylvester's construction) and assign row (j mod 8) to block j.
        self.F_WH: np.ndarray = np.zeros((self.n_qubits, self.total_features))

        def hadamard(n: int) -> np.ndarray:
            if n == 1:
                return np.array([[1]])
            else:
                H = hadamard(n // 2)
                return np.block([[H, H], [H, -H]])

        H8: np.ndarray = hadamard(block_size).astype(int)  # 8x8 Hadamard matrix
        for j in range(self.n_qubits):
            start_idx = j * block_size
            end_idx = (j + 1) * block_size
            self.F_WH[j, start_idx:end_idx] = H8[j % block_size, :]

        # Define dynamic local clustering using overlapping groups.
        # For demonstration, we define three clusters with overlapping feature indices:
        # Cluster 0: features 0 to 39
        # Cluster 1: features 20 to 59
        # Cluster 2: features 40 to 79
        self.local_clusters = [np.arange(0, 40, dtype=int),
                               np.arange(20, 60, dtype=int),
                               np.arange(40, 80, dtype=int)]

        # Multi-qubit assignment function: assign each qubit j to two clusters: D(j) = { j mod 3, (j + 1) mod 3 }
        self.qubit_clusters = [[j % 3, (j + 1) % 3] for j in range(self.n_qubits)]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Channel Global Projection with Dynamic Weighted Overlap and Optimized Calibration.

        Steps:
          1. Apply Hadamard gates to initialize all qubits in superposition.
          2. Compute global contributions from two channels:
                - PCA channel: G^PCA_j = Σ_i F_PCA[j,i] * x[i]
                - Walsh-Hadamard channel: G^WH_j = Σ_i F_WH[j,i] * x[i]
          3. Combine the two global contributions using weight ω:
                G_j = ω * G^PCA_j + (1 - ω) * G^WH_j
          4. Compute a local term for each qubit j using overlapping clusters:
                L_j = Σ_{c in D(j)} Σ_{i in cluster c} (α_i * x[i])
          5. Calculate the rotation angle:
                θ_j = 2π * [ λ₁ * G_j + λ₂ * L_j ]
          6. Apply an RY rotation with angle θ_j on qubit j.
          7. Create a ring entanglement topology by applying Controlled-Z gates between adjacent qubits,
             closing the ring by entangling the last qubit with the first.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Initialize qubits with Hadamard gates
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute global contributions from both PCA and Walsh-Hadamard channels
        global_PCA = []
        global_WH = []
        for j in range(self.n_qubits):
            # Compute channel outputs as the weighted sum over the entire feature vector
            G_PCA = np.sum(self.F_PCA[j, :] * x)
            G_WH = np.sum(self.F_WH[j, :] * x)
            global_PCA.append(G_PCA)
            global_WH.append(G_WH)

        # Step 3: Combine the two channels with the adaptive weight ω
        global_combined = [self.omega * g_pca + (1 - self.omega) * g_wh for g_pca, g_wh in zip(global_PCA, global_WH)]

        # Step 4: Compute local contributions for each qubit using the assigned overlapping clusters
        local_terms = []
        for j in range(self.n_qubits):
            L_j = 0.0
            for cluster_idx in self.qubit_clusters[j]:
                cluster_features = self.local_clusters[cluster_idx]
                L_j += np.sum(self.alpha[cluster_features] * x[cluster_features])
            local_terms.append(L_j)

        # Step 5: Compute rotation angles and apply RY rotations
        for j in range(self.n_qubits):
            theta = 2 * np.pi * (self.lambda1 * global_combined[j] + self.lambda2 * local_terms[j])
            qml.RY(phi=theta, wires=[j])

        # Step 6: Establish a ring entanglement topology via Controlled-Z gates
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by applying a CZ between the last and first qubit
        qml.CZ(wires=[self.n_qubits - 1, 0])
