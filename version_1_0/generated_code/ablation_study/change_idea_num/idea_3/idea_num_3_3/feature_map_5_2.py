import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ClusteredDifferentialRotationWithCorrelationEnhancedBridgingFeatureMap(BaseFeatureMap):
    """Clustered Differential Rotation with Correlation-Enhanced Bridging feature map.
    
    This feature map processes an 80-dimensional PCA-reduced input by partitioning it equally among 10 qubits,
    with each qubit receiving 8 features. For each qubit j (0 <= j < 10), an 8-layer rotation sequence is applied
    in the following order:
        R_Y(α_{j,1} * x[8*j + 0]),
        R_Z(α_{j,2} * x[8*j + 1]),
        R_Y(α_{j,3} * x[8*j + 2]),
        R_Z(α_{j,4} * x[8*j + 3]),
        R_X(α_{j,5} * x[8*j + 4]),
        R_Y(α_{j,6} * x[8*j + 5]),
        R_Z(α_{j,7} * x[8*j + 6]),
        R_Y(α_{j,8} * x[8*j + 7]).
    The scaling factors α_{j,k} are fixed and precomputed based on PCA variance contributions and are normalized
    relative to the maximum variance observed.
    
    For entanglement, the qubits are assumed to be grouped into two clusters (by default, qubits 0-4 and 5-9).
    Within each cluster, a local ring entanglement is applied using CNOT gates between adjacent qubits.
    For global feature integration, a bridging operator U_bridge^corr is applied across clusters. When a precomputed
    correlation matrix is provided, for each pair (i, j) with i in cluster1 and j in cluster2, if the correlation
    exceeds a defined threshold (default: 0.75), a CRZ gate is applied with rotation angle equal to beta times the
    excess correlation. If no correlation matrix is provided, the pivotal qubit from each cluster (with maximum PCA
    variance) is connected via a CRZ gate with a fixed angle beta.
    
    Overall, the circuit is given by:
      |Φ(x)⟩ = U_bridge^corr ⋅ ( ⨂_{c=1}^{2} U_ring^(c) ) ⋅ ⨂_{j=1}^{10} [ rotations on qubit j ] |0⟩^(⊗10).
    
    Attributes:
      - n_qubits (int): Number of qubits (default 10).
      - scaling_factors (np.ndarray): A (10 × 8) array of fixed scaling factors α_{j,k}. If None, each row defaults to
          [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit. 
          Default is np.linspace(1.0, 0.1, n_qubits).
      - correlation_matrix (np.ndarray or None): Optional (n_qubits × n_qubits) matrix of pairwise correlations.
      - bridge_threshold (float): Threshold for correlation-based bridging (default 0.75).
      - beta (float): Fixed scaling factor for the excess correlation in bridging (default 0.5).
    """

    def __init__(self, n_qubits: int = 10,
                 scaling_factors: np.ndarray = None,
                 pca_variances: np.ndarray = None,
                 correlation_matrix: np.ndarray = None,
                 bridge_threshold: float = 0.75,
                 beta: float = 0.5) -> None:
        """Initialize the Clustered Differential Rotation with Correlation-Enhanced Bridging feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors α_{j,k}.
                If None, defaults to tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
            pca_variances (np.ndarray): A 1D array of length n_qubits with PCA variances per qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
            correlation_matrix (np.ndarray): Optional (n_qubits x n_qubits) correlation matrix for bridging.
            bridge_threshold (float): Threshold for establishing a bridging connection based on correlation.
                Default is 0.75.
            beta (float): Scaling factor for the excess correlation in the bridging operator. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features divided among 10 qubits

        # Set default scaling factors if not provided
        if scaling_factors is None:
            default_factors = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.scaling_factors = np.tile(default_factors, (n_qubits, 1))
        else:
            if scaling_factors.shape != (n_qubits, self.features_per_qubit):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, {self.features_per_qubit}), but got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        # Set PCA variances
        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            if pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must have length {n_qubits}, but got {pca_variances.shape[0]}")
            self.pca_variances = pca_variances

        self.correlation_matrix = correlation_matrix  # Can be None
        self.bridge_threshold = bridge_threshold
        self.beta = beta

        # For clustering, we define default clusters: first half and second half
        self.cluster1 = list(range(0, n_qubits // 2))
        self.cluster2 = list(range(n_qubits // 2, n_qubits))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Clustered Differential Rotation with Correlation-Enhanced Bridging feature map.

        The circuit is built in three stages:
          1. Local Encoding: Partition the 80-dimensional input into 10 blocks of 8 features, then for each qubit j,
             apply the 8-gate rotation sequence:
               R_Y(α_{j,1} * x[8*j + 0]),
               R_Z(α_{j,2} * x[8*j + 1]),
               R_Y(α_{j,3} * x[8*j + 2]),
               R_Z(α_{j,4} * x[8*j + 3]),
               R_X(α_{j,5} * x[8*j + 4]),
               R_Y(α_{j,6} * x[8*j + 5]),
               R_Z(α_{j,7} * x[8*j + 6]),
               R_Y(α_{j,8} * x[8*j + 7]).
          2. Local Ring Entanglement: Within each default cluster (cluster1 and cluster2), apply CNOT gates in a ring
             (i.e. between each pair of adjacent qubits with wrap-around).
          3. Extended Global Bridging (U_bridge^corr):
             - If a correlation matrix is provided, for each pair (i, j) with i in cluster1 and j in cluster2,
               if the correlation exceeds the bridge_threshold, compute the excess correlation (corr - threshold) and
               apply a CRZ gate with angle = beta * (corr - threshold).
             - If no correlation matrix is provided, identify the pivotal qubit in each cluster (with maximum PCA variance)
               and apply a CRZ gate with a fixed angle beta between these pivotal qubits.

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
        for cluster in [self.cluster1, self.cluster2]:
            n_cluster = len(cluster)
            for idx in range(n_cluster):
                control = cluster[idx]
                target = cluster[(idx + 1) % n_cluster]  # wrap-around
                qml.CNOT(wires=[control, target])

        # Stage 3: Extended Global Bridging
        if self.correlation_matrix is not None:
            # For every pair (i, j) with i in cluster1 and j in cluster2, add bridging if correlation exceeds threshold
            for i in self.cluster1:
                for j in self.cluster2:
                    corr = self.correlation_matrix[i, j]
                    if corr > self.bridge_threshold:
                        excess = corr - self.bridge_threshold
                        angle = self.beta * excess
                        qml.CRZ(phi=angle, wires=[i, j])
        else:
            # If no correlation matrix is provided, bridge the pivotal qubits
            pivotal_cluster1 = self.cluster1[np.argmax(self.pca_variances[self.cluster1])]
            pivotal_cluster2 = self.cluster2[np.argmax(self.pca_variances[self.cluster2])]
            qml.CRZ(phi=self.beta, wires=[pivotal_cluster1, pivotal_cluster2])
