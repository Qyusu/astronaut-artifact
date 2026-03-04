import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional helper functions can be defined below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Hierarchical Cluster-based Global-Local Feature Map with Overlapping Qubit Participation and Optimized Calibration.

    This feature map encodes an 80-dimensional input into a quantum circuit via a two-level hierarchical clustering approach.
    The procedure is as follows:
      1. Normalize the input features using PCA explained variances to obtain scaling factors, α_i.
      2. Compute a global component for each qubit using a fixed 10×80 projection matrix F^(g) based on a Walsh-Hadamard
         deterministic transform, tailored for different qubit subsets.
           G_j = Σ_{i=1}^{80} F^(g)_{ji} * x_i
      3. Partition the 80 features into overlapping clusters at two hierarchical levels:
           - Low-level clusters (4 clusters):
               Cluster 0: features 0 to 29
               Cluster 1: features 20 to 49
               Cluster 2: features 40 to 69
               Cluster 3: features 60 to 79
           - High-level clusters (2 clusters):
               Cluster 0: features 0 to 44
               Cluster 1: features 35 to 79
      4. Assign each qubit an overlapping set of clusters from each level using:
             Low-level assignment for qubit j: { j mod 4, (j+1) mod 4 }
             High-level assignment for qubit j: { j mod 2, (j+1) mod 2 }
      5. For each cluster, compute a local contribution as the weighted sum of its features:
             L = Σ_{i in cluster} (α_i * x_i)
      6. For each qubit j, combine the contributions:
             θ_j = 2π * [ λ₁ * G_j + λ₂ * (sum(L_low for assigned low-level clusters) + sum(L_high for assigned high-level clusters)) ]
      7. The quantum circuit is constructed by:
             - Initializing qubits with Hadamard gates
             - Encoding the computed angles using RY rotations
             - Applying a ring entanglement topology via Controlled‑Z gates between neighboring qubits
               (including the connection from the last to the first qubit)

    Args:
        n_qubits (int): Number of qubits (recommended 10 for this simulator).
        total_features (int): Dimensionality of the input data (must be 80).
        lambda1 (float): Calibration constant for the global component (default: 1.0).
        lambda2 (float): Calibration constant for the local components (default: 1.0).
        explained_variances (np.ndarray, optional): 1D numpy array of PCA explained variances with shape (80,).
            If not provided, a default linear range between 0.1 and 1.0 is used.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, lambda1: float = 1.0, lambda2: float = 1.0,
                 explained_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.lambda1: float = lambda1
        self.lambda2: float = lambda2

        if total_features != 80:
            raise ValueError(f"total_features must be 80 for this feature map, got {total_features}.")

        # Initialize PCA explained variances; if not provided, use a default linear spacing between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Compute individual scaling factors: α_i = p_i / (sum_j p_j)
        total_var: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_var

        # Construct the fixed global projection matrix F^(g) using a Walsh-Hadamard based deterministic transform
        # Determine the next power of 2 greater than or equal to total_features
        next_power = 1
        while next_power < self.total_features:
            next_power *= 2

        # Define a helper function to generate a Hadamard matrix using Sylvester's construction
        def hadamard(n: int) -> np.ndarray:
            if n == 1:
                return np.array([[1]])
            else:
                H = hadamard(n // 2)
                return np.block([[H, H], [H, -H]])

        # Generate the full Hadamard matrix and extract a slice of size (n_qubits x total_features)
        H_full: np.ndarray = hadamard(next_power).astype(float)
        self.F_global: np.ndarray = H_full[:self.n_qubits, :self.total_features].copy()

        # Tailor weights for different qubit subsets by scaling each row (e.g., scaling factor increases slightly with qubit index)
        for j in range(self.n_qubits):
            self.F_global[j, :] = (1 + 0.1 * j) * self.F_global[j, :]

        # Define low-level clusters (4 overlapping clusters)
        self.low_clusters = [np.arange(0, 30, dtype=int),
                             np.arange(20, 50, dtype=int),
                             np.arange(40, 70, dtype=int),
                             np.arange(60, 80, dtype=int)]

        # Define high-level clusters (2 overlapping clusters)
        self.high_clusters = [np.arange(0, 45, dtype=int),
                              np.arange(35, 80, dtype=int)]

        # Overlapping assignment: each qubit gets two low-level and two high-level clusters
        self.qubit_low_clusters = [[j % 4, (j + 1) % 4] for j in range(self.n_qubits)]
        self.qubit_high_clusters = [[j % 2, (j + 1) % 2] for j in range(self.n_qubits)]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hierarchical Cluster-based Global-Local Feature Map with Overlapping Qubit Participation.

        Steps:
          1. Apply Hadamard gates to initialize each qubit in equal superposition.
          2. Compute the global contribution for each qubit:
                   G_j = Σ_{i=1}^{80} F^(g)[j,i] * x[i].
          3. For each low-level cluster, compute the local contribution:
                   L_low = Σ_{i in cluster} (α_i * x[i]).
          4. For each high-level cluster, compute the local contribution:
                   L_high = Σ_{i in cluster} (α_i * x[i]).
          5. For each qubit j, sum the contributions from the assigned low-level and high-level clusters:
                   low_sum = Σ_{c in C_low(j)} L_low[c]
                   high_sum = Σ_{c in C_high(j)} L_high[c]
          6. Calculate the rotation angle:
                   θ_j = 2π * [λ₁ * G_j + λ₂ * (low_sum + high_sum)].
          7. Apply an RY rotation with the computed angle on qubit j.
          8. Implement a ring entanglement by applying Controlled‑Z gates between adjacent qubits,
             and between the last and the first qubit.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Initialize each qubit in equal superposition using Hadamard gates.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute the global contribution for each qubit using the fixed projection matrix
        global_contrib = []
        for j in range(self.n_qubits):
            G_j = np.dot(self.F_global[j, :], x)
            global_contrib.append(G_j)

        # Step 3: Compute low-level local contributions for each defined low-level cluster
        low_local = []
        for cluster in self.low_clusters:
            L_low = np.sum(self.alpha[cluster] * x[cluster])
            low_local.append(L_low)

        # Step 4: Compute high-level local contributions for each defined high-level cluster
        high_local = []
        for cluster in self.high_clusters:
            L_high = np.sum(self.alpha[cluster] * x[cluster])
            high_local.append(L_high)

        # Step 5 & 6: For each qubit, aggregate contributions from assigned clusters and compute the rotation angle
        for j in range(self.n_qubits):
            # Aggregate low-level contributions from the two clusters assigned to qubit j
            low_sum = sum(low_local[idx] for idx in self.qubit_low_clusters[j])
            # Aggregate high-level contributions from the two clusters assigned to qubit j
            high_sum = sum(high_local[idx] for idx in self.qubit_high_clusters[j])
            
            # Calculate final rotation angle: θ_j = 2π * (λ₁ * G_j + λ₂ * (low_sum + high_sum))
            angle = 2 * np.pi * (self.lambda1 * global_contrib[j] + self.lambda2 * (low_sum + high_sum))
            qml.RY(phi=angle, wires=[j])

        # Step 7: Apply ring entanglement using Controlled-Z gates between adjacent qubits
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by entangling the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
