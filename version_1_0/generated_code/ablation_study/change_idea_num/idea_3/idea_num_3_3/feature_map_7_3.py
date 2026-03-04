import numpy as np
import pennylane as qml
from sklearn.cluster import KMeans
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiscaleStackedEncodingWithOptimizedGlobalBridgeFeatureMap(BaseFeatureMap):
    """Multiscale Stacked Encoding with Optimized Global Bridge feature map.

    This feature map implements a two-layer stacked encoding to capture both local and global feature interactions.
    The 80-dimensional PCA-reduced input is evenly partitioned into 10 blocks (8 features per qubit).

    In the first encoding layer, each qubit j undergoes an 8-gate rotation sequence U₁⁽ʲ⁾(x):
      R_Y(α₍j,1₎·x[8*j+0]),
      R_Z(α₍j,2₎·x[8*j+1]),
      R_Y(α₍j,3₎·x[8*j+2]),
      R_Z(α₍j,4₎·x[8*j+3]),
      R_X(α₍j,5₎·x[8*j+4]),
      R_Y(α₍j,6₎·x[8*j+5]),
      R_Z(α₍j,7₎·x[8*j+6]),
      R_Y(α₍j,8₎·x[8*j+7]).
    These scaling factors are fixed and derived from robust (MAD-based) statistics.
    A local ring entanglement U_ring^(1) is then applied via CNOT gates connecting adjacent qubits in a ring topology.

    In the second encoding layer, each qubit j undergoes a modified 8-gate rotation sequence U₂⁽ʲ⁾(x):
      R_Z(β₍j,1₎·x[8*j+0]),
      R_Y(β₍j,2₎·x[8*j+1]),
      R_Z(β₍j,3₎·x[8*j+2]),
      R_Y(β₍j,4₎·x[8*j+3]),
      R_X(β₍j,5₎·x[8*j+4]),
      R_Z(β₍j,6₎·x[8*j+5]),
      R_Y(β₍j,7₎·x[8*j+6]),
      R_Z(β₍j,8₎·x[8*j+7]).
    A second local ring entanglement U_ring^(2) is applied after these rotations.

    Finally, global entanglement is achieved by clustering the qubits based on precomputed PCA variances using k-means
    (defaulting to 2 clusters). The centroids (pivotal qubits with highest variance in each cluster) are then interconnected
    via bridging CNOT gates, forming the global bridging operator U_bridge^(global).

    Overall, the state preparation is:
      |Φ(x)⟩ = U_bridge^(global) · U_ring^(2) [ ⊗₍j=1₎⁽¹⁰⁾ U₂⁽ʲ⁾(x) ] · U_ring^(1) [ ⊗₍j=1₎⁽¹⁰⁾ U₁⁽ʲ⁾(x) ] |0⟩^(⊗10).

    Attributes:
      - n_qubits (int): Number of qubits (default 10).
      - alpha_factors (np.ndarray): (n_qubits x 8) scaling factors for the first rotation layer U₁⁽ʲ⁾(x).
            Default: each row is [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - beta_factors (np.ndarray): (n_qubits x 8) scaling factors for the second rotation layer U₂⁽ʲ⁾(x).
            Default: each row is [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): 1D array of length n_qubits representing PCA variances. Default: np.linspace(1.0, 0.1, n_qubits).
      - n_clusters (int): Number of clusters for global bridging (default 2).
      - clusters (list): List of clusters (each a list of qubit indices) from k-means clustering on PCA variances.
      - centroids (list): List of qubit indices with maximum variance in each cluster.
    """

    def __init__(self, n_qubits: int = 10, n_clusters: int = 2,
                 alpha_factors: np.ndarray = None, beta_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features divided among qubits
        self.n_clusters = n_clusters

        # Initialize alpha_factors for the first rotation layer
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
                raise ValueError("alpha_factors must be a 1D or 2D array")

        # Initialize beta_factors for the second rotation layer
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
                raise ValueError("beta_factors must be a 1D or 2D array")

        # Initialize PCA variances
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

        # Determine centroids: qubit with maximum PCA variance in each cluster
        self.centroids = []
        for cluster in self.clusters:
            centroid = cluster[0]
            for j in cluster:
                if self.pca_variances[j] > self.pca_variances[centroid]:
                    centroid = j
            self.centroids.append(centroid)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit is built in two stacked layers:
          First Layer:
            - Apply U₁⁽ʲ⁾(x) for each qubit j using the sequence:
                R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y
            - Apply a local ring entanglement U_ring^(1): for all qubits, apply CNOT between j and (j+1) mod n_qubits.
          Second Layer:
            - Apply U₂⁽ʲ⁾(x) for each qubit j using the sequence:
                R_Z, R_Y, R_Z, R_Y, R_X, R_Z, R_Y, R_Z
            - Apply a local ring entanglement U_ring^(2) similarly.
          Global Bridging:
            - Connect the centroids of the clusters (as determined by k-means) via CNOT gates to form U_bridge^(global).

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # First Layer: U₁⁽ʲ⁾(x) rotations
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

        # First Layer: U_ring^(1) - local ring entanglement
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Second Layer: U₂⁽ʲ⁾(x) rotations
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

        # Second Layer: U_ring^(2) - local ring entanglement
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Global Bridging: U_bridge^(global) - connect centroids of clusters
        if len(self.centroids) > 1:
            for i in range(len(self.centroids) - 1):
                for j in range(i + 1, len(self.centroids)):
                    qml.CNOT(wires=[self.centroids[i], self.centroids[j]])
        else:
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
