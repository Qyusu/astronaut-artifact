import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Adaptive Cluster-based Global-Local Feature Map with Distinct Projection Weights and Ring Entanglement.

    This feature map encodes an 80-dimensional input vector into a quantum circuit. The design:
      1. Clusters the 80 features into 5 clusters (each of size 16) using pre-computed weights derived from PCA explained variances.
      2. Assigns each feature an individual scaling factor, α_i, computed as p_i/sum(p), with robust normalization for the local contributions.
      3. Uses distinct fixed projection matrices for two global groups: qubits in the first half (group 1) use projection matrix F^(1) and those in the second half (group 2) use F^(2).
         For qubit j in group k, the global contribution is computed as G_j = Σ_{i=1}^{80} F^(k)_{ji} * x_i.
      4. Each cluster (m = 0,...,4) has a local contribution L_m computed as the weighted (and normalized) sum of the features belonging to that cluster.
         A fixed assignment maps each cluster to a pair of qubits (e.g. cluster 0 to qubits 0–1, cluster 1 to qubits 2–3, etc.).
      5. For each qubit j, the rotation angle is given by θ_j = 2π (λ₁ · G_j + λ₂ · L_{c(j)}), where c(j) returns the cluster assigned to qubit j.
      6. The circuit is initialized with Hadamard gates on all qubits, followed by R_y rotations for encoding, and finalized with a ring entanglement layer using Controlled-Z gates.

    Args:
        n_qubits (int): Number of qubits in the circuit (recommended 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of the input data (should be 80).
        lambda1 (float): Calibration constant for the global component (default 1.0).
        lambda2 (float): Calibration constant for the local component (default 1.0).
        explained_variances (np.ndarray, optional): A 1D array of PCA explained variances (shape: (total_features,)).
            If not provided, a default linearly spaced array between 0.1 and 1.0 is used.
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

        # Set PCA explained variances. If not provided, default to a linear range between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Compute scaling factors alpha (α_i = p_i / Σ_k p_k)
        total_variance: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_variance

        # Global projection matrices:
        # Divide qubits into two groups. For qubits in group1 (first half) use F1; for group2 (second half) use F2.
        self.half: int = n_qubits // 2
        # F1: shape (n_qubits_firstHalf, total_features); using the normalized alpha repeated for each qubit
        self.F1: np.ndarray = np.tile(self.alpha, (self.half, 1))
        # F2: distinct projection weights; for illustration, we use a scaled version of alpha
        self.F2: np.ndarray = 1.2 * np.tile(self.alpha, (n_qubits - self.half, 1))

        # Local clustering of features:
        # Partition the 80 features into 5 clusters. Each cluster will have 16 features.
        self.num_clusters: int = 5
        self.cluster_size: int = self.total_features // self.num_clusters  # 80/5 = 16

        # Create an assignment for qubits to clusters.
        # For a 10-qubit system, we map cluster 0 -> qubits 0-1, cluster 1 -> qubits 2-3, etc.
        group_size: int = self.n_qubits // self.num_clusters  # For 10 qubits and 5 clusters, group_size = 2
        self.qubit_cluster = [min(j // group_size, self.num_clusters - 1) for j in range(self.n_qubits)]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adaptive Cluster-based Global-Local Feature Map with Distinct Projection Weights and Ring Entanglement.

        Circuit steps:
          1. Apply Hadamard gates on all qubits to initialize an equal superposition.
          2. Compute the global contribution for each qubit using its designated projection matrix:
               - For qubit j in group 1 (j < half): G_j = Σ_i F1[j,i] * x_i
               - For qubit j in group 2 (j >= half): G_j = Σ_i F2[j-half,i] * x_i
          3. For each of the 5 clusters, compute a local contribution L_m from the features in that cluster:
                 L_m = (Σ_{i in cluster m} α_i * x_i) / (Σ_{i in cluster m} α_i + ε)
          4. For each qubit j, determine its cluster assignment c = c(j) and compute rotation angle:
                 θ_j = 2π (λ₁ * G_j + λ₂ * L_c)
          5. Apply an R_y rotation on each qubit with the computed angle.
          6. Build a ring entanglement layer using Controlled-Z (CZ) gates between adjacent qubits, closing the ring between the last and first qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Apply Hadamard gate to all qubits to create an equal superposition.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute the global contributions for each qubit using its designated projection matrix
        global_contributions = []
        for j in range(self.n_qubits):
            if j < self.half:
                # Qubit belongs to group 1: use F1
                G_j = np.dot(self.F1[j, :], x)
            else:
                # Qubit belongs to group 2: use F2
                G_j = np.dot(self.F2[j - self.half, :], x)
            global_contributions.append(G_j)

        # Step 3: Compute local cluster contributions
        local_contributions = np.zeros(self.num_clusters)
        eps = 1e-10  # small constant to avoid division by zero
        for m in range(self.num_clusters):
            start_index: int = m * self.cluster_size
            end_index: int = (m + 1) * self.cluster_size
            # Compute weighted sum for cluster m
            cluster_sum: float = np.dot(self.alpha[start_index:end_index], x[start_index:end_index])
            # Robust normalization using the sum of weights for the cluster
            weight_sum: float = np.sum(self.alpha[start_index:end_index])
            local_contributions[m] = cluster_sum / (weight_sum + eps)

        # Step 4: For each qubit, determine its cluster and apply an R_y rotation with the computed angle
        for j in range(self.n_qubits):
            # Get the cluster assignment for qubit j
            cluster_index: int = self.qubit_cluster[j]
            # Compute the rotation angle θ_j = 2π * (λ₁ * G_j + λ₂ * L_cluster)
            angle: float = 2 * np.pi * (self.lambda1 * global_contributions[j] + self.lambda2 * local_contributions[cluster_index])
            qml.RY(phi=angle, wires=[j])

        # Step 5: Apply ring entanglement using Controlled-Z gates between neighboring qubits
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring: connect the last qubit to the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
