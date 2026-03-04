import numpy as np
import pennylane as qml
from sklearn.cluster import KMeans
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HeterogeneousRotationLayersWithDynamicClusterBridgingFeatureMap(BaseFeatureMap):
    """Heterogeneous Rotation Layers with Dynamic Cluster Bridging feature map.
    
    This feature map diverges from uniform encoding by assigning alternate fixed rotation sequences to adjacent qubits.
    The 80-dimensional PCA-reduced input is evenly partitioned into 10 blocks (8 features per qubit).
    For each qubit j, a fixed 8-gate rotation sequence is applied according to:

      If (j+1) is odd (i.e. for 0-indexed j even):
        U^(j)(x) = R_Y(α_{j,1} * x[8*j+0])
                     R_Z(α_{j,2} * x[8*j+1])
                     R_Y(α_{j,3} * x[8*j+2])
                     R_Z(α_{j,4} * x[8*j+3])
                     R_X(α_{j,5} * x[8*j+4])
                     R_Y(α_{j,6} * x[8*j+5])
                     R_Z(α_{j,7} * x[8*j+6])
                     R_Y(α_{j,8} * x[8*j+7])

      If (j+1) is even (i.e. for 0-indexed j odd):
        U^(j)(x) = R_Z(β_{j,1} * x[8*j+0])
                     R_Y(β_{j,2} * x[8*j+1])
                     R_Z(β_{j,3} * x[8*j+2])
                     R_Y(β_{j,4} * x[8*j+3])
                     R_X(β_{j,5} * x[8*j+4])
                     R_Z(β_{j,6} * x[8*j+5])
                     R_Y(β_{j,7} * x[8*j+6])
                     R_Z(β_{j,8} * x[8*j+7])

    After local encoding, a local ring entanglement (U_ring) is implemented by applying CNOT gates between
    adjacent qubits (with wrap-around). Then, a dynamic hierarchical bridging operator (U_bridge^dyn) is applied.
    This operator clusters qubits based on a correlation measure (if provided) or PCA variances, and then connects
    qubits within each cluster. Specifically, for each cluster the qubit with the highest variance (the hub) is
    identified, and CNOT gates are applied from the hub to every other qubit in that cluster. In addition, hubs
    from different clusters are interconnected.

    All rotation angles are scaled by fixed factors derived from robust statistics (e.g., via the median absolute
    deviation of the PCA data) and are non-trainable.
    
    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        features_per_qubit (int): Number of features per qubit (fixed at 8).
        alpha_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for qubits where (j+1) is odd.
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
        beta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for qubits where (j+1) is even.
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
        pca_variances (np.ndarray): A 1D array of length n_qubits representing PCA variance for each qubit.
            If not provided, defaults to np.linspace(1.0, 0.1, n_qubits).
        correlation_matrix (np.ndarray or None): Optional (n_qubits x n_qubits) classical correlation matrix for clustering.
        n_clusters (int): Number of clusters to use for dynamic bridging. Default is 2.
        clusters (list): List of clusters (each a list of qubit indices) determined by k-means clustering on the chosen feature.
        hubs (list): List of hub qubits (one per cluster) with the highest variance in each cluster.
    """
    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 n_clusters: int = 2) -> None:
        """Initialize the Heterogeneous Rotation Layers with Dynamic Cluster Bridging feature map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for qubits with odd (j+1) indices.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            beta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for qubits with even (j+1) indices.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits with PCA variances. If None, defaults to
                np.linspace(1.0, 0.1, n_qubits).
            correlation_matrix (np.ndarray): Optional classical correlation matrix (n_qubits x n_qubits) for clustering.
            n_clusters (int): Number of clusters for dynamic bridging. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features divided among 10 qubits
        self.n_clusters = n_clusters
        self.correlation_matrix = correlation_matrix
        
        # Set alpha_factors for qubits with (j+1) odd
        if alpha_factors is None:
            default_alpha = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.alpha_factors = np.tile(default_alpha, (n_qubits, 1))
        else:
            alpha_factors = np.array(alpha_factors)
            if alpha_factors.ndim == 1:
                if alpha_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, alpha_factors must have length 8, but got {alpha_factors.shape[0]}")
                self.alpha_factors = np.tile(alpha_factors, (n_qubits, 1))
            elif alpha_factors.ndim == 2:
                if alpha_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"alpha_factors must have shape ({n_qubits}, 8), but got {alpha_factors.shape}")
                self.alpha_factors = alpha_factors
            else:
                raise ValueError("alpha_factors must be either 1D or 2D")
        
        # Set beta_factors for qubits with (j+1) even
        if beta_factors is None:
            default_beta = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.beta_factors = np.tile(default_beta, (n_qubits, 1))
        else:
            beta_factors = np.array(beta_factors)
            if beta_factors.ndim == 1:
                if beta_factors.shape[0] != 8:
                    raise ValueError(f"If 1D, beta_factors must have length 8, but got {beta_factors.shape[0]}")
                self.beta_factors = np.tile(beta_factors, (n_qubits, 1))
            elif beta_factors.ndim == 2:
                if beta_factors.shape != (n_qubits, self.features_per_qubit):
                    raise ValueError(f"beta_factors must have shape ({n_qubits}, 8), but got {beta_factors.shape}")
                self.beta_factors = beta_factors
            else:
                raise ValueError("beta_factors must be either 1D or 2D")

        # Set PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances
        
        # Determine clustering for dynamic bridging
        # If correlation_matrix is provided, use the mean correlation of each qubit; else, use PCA variances
        if self.correlation_matrix is not None:
            # Compute average correlation for each qubit
            features = np.mean(self.correlation_matrix, axis=1).reshape(-1, 1)
        else:
            features = self.pca_variances.reshape(-1, 1)
        
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        labels = kmeans.fit_predict(features)
        clusters = []
        for label in range(self.n_clusters):
            cluster_indices = [j for j in range(self.n_qubits) if labels[j] == label]
            clusters.append(cluster_indices)
        self.clusters = clusters

        # Determine hub (centroid) of each cluster as the qubit with the maximum PCA variance
        self.hubs = []
        for cluster in self.clusters:
            hub = cluster[0]
            for j in cluster:
                if self.pca_variances[j] > self.pca_variances[hub]:
                    hub = j
            self.hubs.append(hub)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit is constructed as follows:
          1. Local Encoding: For each qubit j, partition x into blocks of 8 and apply a rotation sequence U^(j)(x).
             For qubit j (0-indexed):
               - If j is even (i.e. j+1 is odd), apply:
                   R_Y(α_{j,1} * x[8*j + 0])
                   R_Z(α_{j,2} * x[8*j + 1])
                   R_Y(α_{j,3} * x[8*j + 2])
                   R_Z(α_{j,4} * x[8*j + 3])
                   R_X(α_{j,5} * x[8*j + 4])
                   R_Y(α_{j,6} * x[8*j + 5])
                   R_Z(α_{j,7} * x[8*j + 6])
                   R_Y(α_{j,8} * x[8*j + 7])
               - If j is odd (i.e. j+1 is even), apply:
                   R_Z(β_{j,1} * x[8*j + 0])
                   R_Y(β_{j,2} * x[8*j + 1])
                   R_Z(β_{j,3} * x[8*j + 2])
                   R_Y(β_{j,4} * x[8*j + 3])
                   R_X(β_{j,5} * x[8*j + 4])
                   R_Z(β_{j,6} * x[8*j + 5])
                   R_Y(β_{j,7} * x[8*j + 6])
                   R_Z(β_{j,8} * x[8*j + 7])
          2. Local Ring Entanglement (U_ring): Apply CNOT gates between each qubit and its neighbor (cyclically for all 10 qubits).
          3. Dynamic Hierarchical Bridging (U_bridge^dyn):
             For each cluster determined by k-means, connect the hub to every other qubit in that cluster with CNOTs,
             and additionally interconnect the hubs across clusters via CNOT gates.
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Stage 1: Local Encoding
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            if j % 2 == 0:
                # Use alpha_factors for qubits where (j+1) is odd
                qml.RY(phi=self.alpha_factors[j, 0] * x[base + 0], wires=[j])
                qml.RZ(phi=self.alpha_factors[j, 1] * x[base + 1], wires=[j])
                qml.RY(phi=self.alpha_factors[j, 2] * x[base + 2], wires=[j])
                qml.RZ(phi=self.alpha_factors[j, 3] * x[base + 3], wires=[j])
                qml.RX(phi=self.alpha_factors[j, 4] * x[base + 4], wires=[j])
                qml.RY(phi=self.alpha_factors[j, 5] * x[base + 5], wires=[j])
                qml.RZ(phi=self.alpha_factors[j, 6] * x[base + 6], wires=[j])
                qml.RY(phi=self.alpha_factors[j, 7] * x[base + 7], wires=[j])
            else:
                # Use beta_factors for qubits where (j+1) is even
                qml.RZ(phi=self.beta_factors[j, 0] * x[base + 0], wires=[j])
                qml.RY(phi=self.beta_factors[j, 1] * x[base + 1], wires=[j])
                qml.RZ(phi=self.beta_factors[j, 2] * x[base + 2], wires=[j])
                qml.RY(phi=self.beta_factors[j, 3] * x[base + 3], wires=[j])
                qml.RX(phi=self.beta_factors[j, 4] * x[base + 4], wires=[j])
                qml.RZ(phi=self.beta_factors[j, 5] * x[base + 5], wires=[j])
                qml.RY(phi=self.beta_factors[j, 6] * x[base + 6], wires=[j])
                qml.RZ(phi=self.beta_factors[j, 7] * x[base + 7], wires=[j])
        
        # Stage 2: Local Ring Entanglement (U_ring)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # Stage 3: Dynamic Hierarchical Bridging (U_bridge^dyn)
        # Within each cluster, connect the hub (with maximum variance) to all other qubits in that cluster
        for cluster in self.clusters:
            if len(cluster) > 0:
                # Identify hub in this cluster
                hub = cluster[0]
                for j in cluster:
                    if self.pca_variances[j] > self.pca_variances[hub]:
                        hub = j
                for q in cluster:
                    if q != hub:
                        qml.CNOT(wires=[hub, q])
        
        # Interconnect the hubs from different clusters
        if len(self.hubs) > 1:
            for i in range(len(self.hubs) - 1):
                for j in range(i + 1, len(self.hubs)):
                    qml.CNOT(wires=[self.hubs[i], self.hubs[j]])
