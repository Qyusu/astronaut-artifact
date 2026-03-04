import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.


class SeedFeatureMap(BaseFeatureMap):
    """
    Overlapping Cluster-based Global-Local Feature Map with Multi-Qubit Assignment and Ring Entanglement.

    This feature map performs the following steps:
      1. Scales each of the 80 input features by an individual PCA-derived factor α_i, computed as
         α_i = p_i / (Σ_k p_k), where p_i is the explained variance of the i-th feature.
      2. Uses a fixed 10x80 global projection matrix F^(g) to compute a global component for each qubit j:
             G_j = Σ_{i=1}^{80} F^(g)_{ji} * x_i.
         Here, F^(g) is constructed so that each qubit emphasizes a different (but overlapping) region of the
         feature space via a Gaussian weighting based on its assigned center.
      3. Forms overlapping clusters of features. In this implementation, three overlapping clusters are defined:
             Cluster 0: features 0-39
             Cluster 1: features 20-59
             Cluster 2: features 40-79
      4. For each cluster c, a local term is computed as:
             L_c = Σ_{i in c} α_i * x_i.
      5. An overlapping assignment function C(j) associates each qubit j with two clusters: 
             C(j) = { j mod 3, (j+1) mod 3 }.
      6. The final rotation angle for qubit j is given by:
             θ_j = 2π * (λ₁ * G_j + λ₂ * Σ_{c ∈ C(j)} L_c),
         where λ₁ and λ₂ are calibration constants.
      7. The circuit is constructed by initializing all qubits in an equal superposition using Hadamard gates,
         followed by RY rotations that encode the computed angles, and finishing with a ring entanglement
         topology using Controlled-Z gates between adjacent qubits (including an entanglement between the
         last and first qubits).

    Args:
        n_qubits (int): Number of qubits (recommended 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of input data (should be 80).
        lambda1 (float): Calibration constant for the global component (default: 1.0).
        lambda2 (float): Calibration constant for the local component (default: 1.0).
        explained_variances (np.ndarray, optional): A 1D numpy array of PCA explained variances of shape (total_features,).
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

        # Set PCA explained variances; if not provided, use a default linear range between 0.1 and 1.0
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances = explained_variances

        # Compute individual scaling factors: α_i = p_i / Σ_k p_k
        total_variance: float = np.sum(self.explained_variances)
        self.alpha: np.ndarray = self.explained_variances / total_variance

        # Construct the global projection matrix F^(g) with shape (n_qubits x total_features).
        # Each row j uses a Gaussian window to emphasize a specific (but overlapping) region of the feature space.
        self.F_global: np.ndarray = np.zeros((self.n_qubits, self.total_features))
        indices = np.arange(self.total_features)
        for j in range(self.n_qubits):
            # Define the center for qubit j across the feature space
            center = j * (self.total_features / self.n_qubits)  # e.g., for 10 qubits and 80 features, center = j*8
            sigma = self.total_features / 5.0  # standard deviation for the Gaussian window
            gaussian_weights = np.exp(-((indices - center) ** 2) / (2 * sigma ** 2))
            # Multiply by the PCA scaling factors for distinct weight patterns
            self.F_global[j, :] = self.alpha * gaussian_weights

        # Define fixed overlapping clusters on the feature indices
        # Cluster 0: features 0-39, Cluster 1: features 20-59, Cluster 2: features 40-79
        self.clusters = [np.arange(0, 40, dtype=int),
                         np.arange(20, 60, dtype=int),
                         np.arange(40, 80, dtype=int)]

        # Overlapping assignment: associate each qubit with two clusters to capture local correlations
        # For qubit j, assign clusters: { j mod 3, (j+1) mod 3 }
        self.qubit_clusters = [ [j % 3, (j + 1) % 3] for j in range(self.n_qubits) ]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Overlapping Cluster-based Global-Local Feature Map with Multi-Qubit Assignment and Ring Entanglement.

        Circuit steps:
          1. Apply Hadamard gates to initialize all qubits in an equal superposition.
          2. Compute the global component for each qubit j:
                   G_j = Σ_{i=1}^{80} F^(g)[j,i] * x[i].
          3. For each predefined cluster c, compute the local term:
                   L_c = Σ_{i in c} (α_i * x[i]).
          4. For each qubit j, sum the local terms from the clusters assigned to it:
                   L_local_j = Σ_{c ∈ C(j)} L_c, where C(j) is defined by the overlapping assignment.
          5. Compute the final rotation angle for qubit j as:
                   θ_j = 2π * (λ₁ * G_j + λ₂ * L_local_j).
          6. Apply RY rotations with the computed angles to encode the data.
          7. Implement a ring entanglement topology by applying Controlled-Z gates
             between adjacent qubits and between the last and first qubit.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Step 1: Initialize all qubits in equal superposition using Hadamard gates.
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])

        # Step 2: Compute global contributions for each qubit
        global_contributions = []
        for j in range(self.n_qubits):
            G_j = np.dot(self.F_global[j, :], x)
            global_contributions.append(G_j)

        # Step 3: Compute local terms for each cluster
        local_terms = []
        for cluster in self.clusters:
            # Sum over the features in the cluster, weighted by their PCA factors
            L_c = np.sum(self.alpha[cluster] * x[cluster])
            local_terms.append(L_c)

        # Step 4 and 5: For each qubit, compute the final rotation angle
        for j in range(self.n_qubits):
            # Get the clusters assigned to qubit j (overlapping assignment)
            cluster_indices = self.qubit_clusters[j]
            local_sum = sum(local_terms[c] for c in cluster_indices)
            # Final rotation angle: θ_j = 2π * (λ₁ * G_j + λ₂ * local_sum)
            angle = 2 * np.pi * (self.lambda1 * global_contributions[j] + self.lambda2 * local_sum)
            qml.RY(phi=angle, wires=[j])

        # Step 6: Apply ring entanglement using Controlled-Z gates
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by entangling the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
