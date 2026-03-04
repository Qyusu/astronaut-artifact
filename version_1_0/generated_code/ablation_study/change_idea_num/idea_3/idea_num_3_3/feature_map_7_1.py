import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from sklearn.cluster import KMeans


class StackedAdaptiveRotationWithHierarchicalBridgingFeatureMap(BaseFeatureMap):
    """Stacked Adaptive Rotation with Hierarchical Bridging feature map.

    This feature map implements a two-layer (stacked) encoding to capture both local and global feature interactions.
    The 80-dimensional PCA-reduced input is evenly partitioned into 10 blocks (each of 8 features), with each block
    assigned to one qubit. In the first encoding layer, each qubit j undergoes an 8-gate rotation sequence:

        U1^(j)(x) = R_Y(α_{j,1} * x[8*j + 0])
                     R_Z(α_{j,2} * x[8*j + 1])
                     R_Y(α_{j,3} * x[8*j + 2])
                     R_Z(α_{j,4} * x[8*j + 3])
                     R_X(α_{j,5} * x[8*j + 4])
                     R_Y(α_{j,6} * x[8*j + 5])
                     R_Z(α_{j,7} * x[8*j + 6])
                     R_Y(α_{j,8} * x[8*j + 7])

    After this layer, a local ring entanglement U_ring^(1) is applied by connecting qubits within clusters 
    determined via k-means clustering on a provided PCA variance profile. Then, a bridging operator U_bridge^(1) 
    connects the centroids (the qubits with the highest variance in each cluster).

    The second encoding layer applies a variant rotation sequence to break symmetry:

        U2^(j)(x) = R_Z(β_{j,1} * x[8*j + 0])
                     R_Y(β_{j,2} * x[8*j + 1])
                     R_Z(β_{j,3} * x[8*j + 2])
                     R_Y(β_{j,4} * x[8*j + 3])
                     R_X(β_{j,5} * x[8*j + 4])
                     R_Z(β_{j,6} * x[8*j + 5])
                     R_Y(β_{j,7} * x[8*j + 6])
                     R_Z(β_{j,8} * x[8*j + 7])

    This layer is followed by its own local ring entanglement U_ring^(2) and bridging operator U_bridge^(2)
    (using the same clustering of qubits) to connect the cluster centroids.

    Overall, the circuit prepares the state as:

        |Φ(x)⟩ = U_bridge^(2) · U_ring^(2) · [⊗_{j=1}^{10} U2^(j)(x)] · U_bridge^(1) · U_ring^(1) · [⊗_{j=1}^{10} U1^(j)(x)] |0⟩^(⊗10).

    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - alpha_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the first rotation layer. 
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - beta_factors (np.ndarray): A (n_qubits x 8) array of scaling factors for the second rotation layer. 
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance (or robust statistic)
            for each qubit. If not provided, defaults to np.linspace(1.0, 0.1, n_qubits).
      - n_clusters (int): Number of clusters for k-means clustering (default: 2).
      - clusters (list of lists): List of clusters (each a list of qubit indices) determined via k-means.
      - centroids (list): List of qubit indices (one per cluster) corresponding to the qubits with maximum variance in each cluster.
    """
    def __init__(self, n_qubits: int = 10,
                 alpha_factors: np.ndarray = None,
                 beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 n_clusters: int = 2) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features evenly divided among qubits
        self.n_clusters = n_clusters

        # Set default scaling factors for first layer (alpha_factors)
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
                    raise ValueError(f"alpha_factors must have shape ({n_qubits}, {self.features_per_qubit}), but got {alpha_factors.shape}")
                self.alpha_factors = alpha_factors
            else:
                raise ValueError("alpha_factors must be either a 1D or 2D array")

        # Set default scaling factors for second layer (beta_factors)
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
                    raise ValueError(f"beta_factors must have shape ({n_qubits}, {self.features_per_qubit}), but got {beta_factors.shape}")
                self.beta_factors = beta_factors
            else:
                raise ValueError("beta_factors must be either a 1D or 2D array")

        # Set PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

        # Perform k-means clustering on the PCA variances
        data = self.pca_variances.reshape(-1, 1)
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        labels = kmeans.fit_predict(data)
        clusters = []
        for label in range(self.n_clusters):
            cluster_indices = [j for j in range(self.n_qubits) if labels[j] == label]
            clusters.append(cluster_indices)
        self.clusters = clusters

        # Determine centroids of clusters: the qubit with maximum variance in each cluster
        self.centroids = []
        for cluster in self.clusters:
            pivot = cluster[0]
            for j in cluster:
                if self.pca_variances[j] > self.pca_variances[pivot]:
                    pivot = j
            self.centroids.append(pivot)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the stacked adaptive rotation with hierarchical bridging feature map.
        
        The circuit is constructed in two stacked layers:
          -- First Layer --
            1. Local Encoding: For each qubit j, apply U1^(j)(x):
                 R_Y(α_{j,1} * x[8*j + 0]),
                 R_Z(α_{j,2} * x[8*j + 1]),
                 R_Y(α_{j,3} * x[8*j + 2]),
                 R_Z(α_{j,4} * x[8*j + 3]),
                 R_X(α_{j,5} * x[8*j + 4]),
                 R_Y(α_{j,6} * x[8*j + 5]),
                 R_Z(α_{j,7} * x[8*j + 6]),
                 R_Y(α_{j,8} * x[8*j + 7]).
            2. Local Ring Entanglement U_ring^(1): For each cluster, apply CNOT gates cyclically among qubits in that cluster.
            3. Bridging U_bridge^(1): Apply CNOT gates between every pair of centroids from different clusters.
          -- Second Layer --
            4. Local Encoding: For each qubit j, apply U2^(j)(x):
                 R_Z(β_{j,1} * x[8*j + 0]),
                 R_Y(β_{j,2} * x[8*j + 1]),
                 R_Z(β_{j,3} * x[8*j + 2]),
                 R_Y(β_{j,4} * x[8*j + 3]),
                 R_X(β_{j,5} * x[8*j + 4]),
                 R_Z(β_{j,6} * x[8*j + 5]),
                 R_Y(β_{j,7} * x[8*j + 6]),
                 R_Z(β_{j,8} * x[8*j + 7]).
            5. Local Ring Entanglement U_ring^(2): For each cluster, again apply cyclic CNOT gates among qubits.
            6. Bridging U_bridge^(2): Apply CNOT gates between each pair of cluster centroids.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # First Layer: U1^{(j)} rotations
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RY(phi=self.alpha_factors[j, 0] * x[base + 0], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 1] * x[base + 1], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 2] * x[base + 2], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.alpha_factors[j, 4] * x[base + 4], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 5] * x[base + 5], wires=[j])
            qml.RZ(phi=self.alpha_factors[j, 6] * x[base + 6], wires=[j])
            qml.RY(phi=self.alpha_factors[j, 7] * x[base + 7], wires=[j])

        # First Layer: U_ring^(1) - local ring entanglement within clusters
        for cluster in self.clusters:
            n_cluster = len(cluster)
            for idx in range(n_cluster):
                control = cluster[idx]
                target = cluster[(idx + 1) % n_cluster]  # cyclic connection within the cluster
                qml.CNOT(wires=[control, target])

        # First Layer: U_bridge^(1) - bridging between cluster centroids
        if len(self.centroids) > 1:
            for i in range(len(self.centroids) - 1):
                for j in range(i + 1, len(self.centroids)):
                    qml.CNOT(wires=[self.centroids[i], self.centroids[j]])
        else:
            # Fallback: if only one cluster, bridge the maximum variance qubit with all others
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])

        # Second Layer: U2^{(j)} rotations
        for j in range(self.n_qubits):
            base = j * self.features_per_qubit
            qml.RZ(phi=self.beta_factors[j, 0] * x[base + 0], wires=[j])
            qml.RY(phi=self.beta_factors[j, 1] * x[base + 1], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 2] * x[base + 2], wires=[j])
            qml.RY(phi=self.beta_factors[j, 3] * x[base + 3], wires=[j])
            qml.RX(phi=self.beta_factors[j, 4] * x[base + 4], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 5] * x[base + 5], wires=[j])
            qml.RY(phi=self.beta_factors[j, 6] * x[base + 6], wires=[j])
            qml.RZ(phi=self.beta_factors[j, 7] * x[base + 7], wires=[j])

        # Second Layer: U_ring^(2) - local ring entanglement within clusters
        for cluster in self.clusters:
            n_cluster = len(cluster)
            for idx in range(n_cluster):
                control = cluster[idx]
                target = cluster[(idx + 1) % n_cluster]
                qml.CNOT(wires=[control, target])

        # Second Layer: U_bridge^(2) - bridging among cluster centroids
        if len(self.centroids) > 1:
            for i in range(len(self.centroids) - 1):
                for j in range(i + 1, len(self.centroids)):
                    qml.CNOT(wires=[self.centroids[i], self.centroids[j]])
        else:
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
