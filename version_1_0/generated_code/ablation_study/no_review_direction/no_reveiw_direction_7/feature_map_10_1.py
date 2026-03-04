import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional helper functions can be defined below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Walsh-Hadamard Global Projection with Enhanced Overlapping Cluster Assignment feature map.

    This feature map encodes an 80-dimensional input into a quantum circuit on 10 qubits.
    The procedure is as follows:
      1. Each of the 80 input features is scaled by a factor, α_i, derived from normalized PCA explained variances.
      2. Global contributions are computed by partitioning the 80 features into 10 disjoint groups of 8 features each.
         For each qubit j, a fixed Walsh-Hadamard pattern (with entries +1 or -1) is applied to the corresponding group,
         yielding G_j = (1/8) * Σ_{i in B(j)} w_{ji} x_i, where B(j) = {j*8, ..., (j+1)*8 - 1}.
      3. In parallel, an overlapping clustering procedure partitions the features into 3 clusters:
             Cluster 0: features 0 to 39
             Cluster 1: features 20 to 59
             Cluster 2: features 40 to 79
         Each cluster c produces a local term, L_c, defined as the average of the scaled features in that cluster:
             L_c = (1/|c|) * Σ_{i in c} (α_i * x_i).
      4. An overlapping assignment function associates each qubit j with two clusters: C(j) = { j mod 3, (j+1) mod 3 }.
      5. The rotation angle for qubit j is then computed as:
             θ_j = 2π [ λ₁ G_j + λ₂ (Σ_{c∈C(j)} L_c) ].
      6. The quantum circuit applies an initial Hadamard layer to all qubits, followed by RY rotations encoding the angles,
         and culminates with a ring entanglement topology using Controlled‑Z gates between neighboring qubits.

    Args:
        n_qubits (int): Number of qubits (for this design, use 10).
        total_features (int): Dimensionality of the input data (must be 80).
        lambda1 (float): Calibration constant for the global component (default: 1.0).
        lambda2 (float): Calibration constant for the local components (default: 1.0).
        explained_variances (np.ndarray, optional): 1D numpy array of PCA explained variances with shape (80,).
            If not provided, a default linear spacing between 0.1 and 1.0 is used.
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

        # Global projection using Walsh-Hadamard transform:
        # Partition the 80 features into 10 groups (each of size 8) and assign a fixed pattern from an 8x8 Hadamard matrix.
        self.F_global: np.ndarray = np.zeros((self.n_qubits, self.total_features))

        # Helper function to generate a Hadamard matrix of size n x n using Sylvester's construction
        def hadamard(n: int) -> np.ndarray:
            if n == 1:
                return np.array([[1]])
            else:
                H = hadamard(n // 2)
                return np.block([[H, H], [H, -H]])

        # Generate an 8x8 Hadamard matrix
        H8: np.ndarray = hadamard(8).astype(int)

        # For each qubit, determine its group and assign the corresponding Hadamard row
        for j in range(self.n_qubits):
            start_idx: int = j * 8
            end_idx: int = (j + 1) * 8
            self.F_global[j, start_idx:end_idx] = H8[j % 8, :]

        # Define overlapping local clusters (3 clusters with overlapping feature indices)
        self.local_clusters = [np.arange(0, 40, dtype=int),   # Cluster 0: features 0 to 39
                               np.arange(20, 60, dtype=int),  # Cluster 1: features 20 to 59
                               np.arange(40, 80, dtype=int)]  # Cluster 2: features 40 to 79

        # Overlapping assignment: Each qubit j is assigned two clusters: { j mod 3, (j+1) mod 3 }
        self.qubit_local_clusters = [[j % 3, (j + 1) % 3] for j in range(self.n_qubits)]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Walsh-Hadamard Global Projection with Enhanced Overlapping Cluster Assignment.

        Steps:
          1. Apply Hadamard gates to all qubits to initialize them in superposition.
          2. Compute the global contribution for each qubit j:
                 G_j = (1/8) * Σ_{i in B(j)} [w_{ji} * x[i]],  where B(j) = {j*8, ..., (j+1)*8 - 1}.
          3. For each local cluster c, compute its local term:
                 L_c = (1/|c|) * Σ_{i in c} [α_i * x[i]].
          4. For each qubit j, aggregate the local contributions from clusters in C(j) = { j mod 3, (j+1) mod 3 }.
          5. Calculate the rotation angle for qubit j as:
                 θ_j = 2π * (λ₁ * G_j + λ₂ * (L_{c1} + L_{c2})).
          6. Apply an RY rotation with angle θ_j on qubit j.
          7. Create a ring entanglement topology by applying Controlled-Z gates between adjacent qubits
             and closing the ring by entangling the last qubit with the first.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply Hadamard gates to initialize all qubits in equal superposition
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Calculate global contributions for each qubit
        global_contrib = []
        for j in range(self.n_qubits):
            # Compute the dot product over the group B(j) and normalize by the group size (8)
            G_j = np.dot(self.F_global[j, :], x) / 8.0
            global_contrib.append(G_j)

        # Step 3: Compute local contributions for each defined local cluster
        local_vals = []
        for cluster in self.local_clusters:
            # Each local term is the average of scaled features in the cluster
            cluster_val = np.sum(self.alpha[cluster] * x[cluster]) / float(len(cluster))
            local_vals.append(cluster_val)

        # Step 4 & 5: For each qubit, aggregate the assigned local contributions and compute the rotation angle
        for j in range(self.n_qubits):
            # Sum local contributions over clusters assigned to qubit j
            local_sum = sum(local_vals[idx] for idx in self.qubit_local_clusters[j])
            # Compute rotation angle: θ_j = 2π * (λ₁ * G_j + λ₂ * local_sum)
            angle = 2 * np.pi * (self.lambda1 * global_contrib[j] + self.lambda2 * local_sum)
            qml.RY(phi=angle, wires=[j])

        # Step 6: Establish a ring entanglement topology via Controlled-Z gates
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by applying a CZ gate between the last and first qubit
        qml.CZ(wires=[self.n_qubits - 1, 0])
