import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from sklearn.cluster import KMeans  # Used for k-means clustering based on PCA variances


class HierarchicalKMeansEntanglementWithStandardizedDifferentialScalingFeatureMap(BaseFeatureMap):
    """Hierarchical K-Means Entanglement with Standardized Differential Scaling feature map.

    This feature map processes an 80-dimensional PCA-reduced input by partitioning it evenly into 10 blocks,
    each providing 8 features to a dedicated qubit. On each qubit, an 8-gate rotation sequence is applied in the
    fixed order:

        R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y

    The rotation angles are scaled by fixed factors α_(j,k) that are derived via robust statistics (e.g., the median
    absolute deviation) of the PCA data and then normalized to an optimal range. 

    Subsequently, the qubits are grouped into clusters using k-means clustering on their PCA variance profiles.
    Within each cluster, a local ring of CNOT gates (U_ring^(c)) is applied to capture immediate inter-qubit
    interactions. Finally, a hierarchical bridging operator U_bridge^(cluster) connects the centroids of these clusters.
    The centroids are selected as the qubits with the highest variance within each cluster, thereby reinforcing the influence
    of the most significant (i.e., high-variance) features while mitigating noise effects.

    Overall, the state preparation is given by:

        |Φ(x)⟩ = U_bridge^(cluster) · ( ⨂_(c=1)^(C) U_ring^(c) ) · ⨂_(j=1)^(10) [ Rotations on qubit j ] |0⟩^(⊗10),

    where, for qubit j, the rotation sequence is:

          R_Y(α_(j,1) * x[8*j + 0])
          R_Z(α_(j,2) * x[8*j + 1])
          R_Y(α_(j,3) * x[8*j + 2])
          R_Z(α_(j,4) * x[8*j + 3])
          R_X(α_(j,5) * x[8*j + 4])
          R_Y(α_(j,6) * x[8*j + 5])
          R_Z(α_(j,7) * x[8*j + 6])
          R_Y(α_(j,8) * x[8*j + 7])

    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factors (np.ndarray): A (10 x 8) array of fixed scaling factors α_(j,k) for each gate on each qubit.
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the variance (or robust statistic)
            for each qubit. If not provided, defaults to np.linspace(1.0, 0.1, n_qubits).
      - n_clusters (int): Number of clusters for grouping qubits via k-means. Default is 2.
      - clusters (list of lists): List of clusters, each containing indices of qubits belonging to that cluster.
      - centroids (list): List of qubit indices, one per cluster, corresponding to the qubit with maximum variance in that cluster.
    """

    def __init__(self, n_qubits: int = 10, n_clusters: int = 2, 
                 scaling_factors: np.ndarray = None, 
                 pca_variances: np.ndarray = None) -> None:
        """Initialize the Hierarchical K-Means Entanglement with Standardized Differential Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_clusters (int): Number of clusters for k-means clustering. Default is 2.
            scaling_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors. If None, defaults to tiling
                  [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03] for all qubits.
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
                  If None, defaults to np.linspace(1.0, 0.1, n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features evenly divided among qubits
        self.n_clusters = n_clusters

        # Set scaling factors
        if scaling_factors is None:
            default_factors = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.scaling_factors = np.tile(default_factors, (n_qubits, 1))
        else:
            scaling_factors = np.array(scaling_factors)
            if scaling_factors.ndim == 1:
                if scaling_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, scaling_factors must have length 8, but got {scaling_factors.shape[0]}")
                self.scaling_factors = np.tile(scaling_factors, (n_qubits, 1))
            elif scaling_factors.ndim == 2:
                if scaling_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"scaling_factors must have shape ({n_qubits}, {self.features_per_qubit}), but got {scaling_factors.shape}")
                self.scaling_factors = scaling_factors
            else:
                raise ValueError("scaling_factors must be either a 1D or 2D array")

        # Set PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

        # Perform k-means clustering on the PCA variances
        # Reshape pca_variances to a 2D array for clustering
        data = self.pca_variances.reshape(-1, 1)
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        labels = kmeans.fit_predict(data)

        # Group qubit indices by cluster label
        clusters = []
        for label in range(self.n_clusters):
            cluster_indices = [j for j in range(self.n_qubits) if labels[j] == label]
            clusters.append(cluster_indices)
        self.clusters = clusters

        # Determine the centroid (pivotal qubit) of each cluster as the one with maximum PCA variance
        self.centroids = []
        for cluster in self.clusters:
            centroid = cluster[0]
            for j in cluster:
                if self.pca_variances[j] > self.pca_variances[centroid]:
                    centroid = j
            self.centroids.append(centroid)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit is constructed in three stages:
          1. Local Encoding: The input vector x (of length 80) is partitioned into 10 blocks of 8 features.
             For each qubit j, the following rotation sequence is applied:

               R_Y(α_(j,1) * x[8*j + 0])
               R_Z(α_(j,2) * x[8*j + 1])
               R_Y(α_(j,3) * x[8*j + 2])
               R_Z(α_(j,4) * x[8*j + 3])
               R_X(α_(j,5) * x[8*j + 4])
               R_Y(α_(j,6) * x[8*j + 5])
               R_Z(α_(j,7) * x[8*j + 6])
               R_Y(α_(j,8) * x[8*j + 7])

          2. Local Ring Entanglement: For each cluster (from k-means), apply CNOT gates between adjacent qubits
             (cyclically) within that cluster.
          3. Hierarchical Bridging: Connect the centroids of the clusters with CNOT gates to bridge the clusters.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Stage 1: Local Encoding
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RY(phi=self.scaling_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.scaling_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 7] * x[base + 7], wires=[j])

        # Stage 2: Local Ring Entanglement within each cluster
        for cluster in self.clusters:
            n_cluster = len(cluster)
            for idx in range(n_cluster):
                control = cluster[idx]
                target = cluster[(idx + 1) % n_cluster]  # wrap-around within the cluster
                qml.CNOT(wires=[control, target])

        # Stage 3: Hierarchical Bridging: Connect the centroids of all clusters
        if len(self.centroids) > 1:
            # For each pair of centroids, apply a bridging CNOT gate
            for i in range(len(self.centroids) - 1):
                for j in range(i + 1, len(self.centroids)):
                    qml.CNOT(wires=[self.centroids[i], self.centroids[j]])
        else:
            # Fallback: if only one cluster exists, connect the qubit with maximum variance to all others
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
