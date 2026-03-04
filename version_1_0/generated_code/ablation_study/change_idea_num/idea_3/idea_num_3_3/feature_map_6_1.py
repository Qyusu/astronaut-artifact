import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ClusteredDifferentialRotationWithCorrelationEnhancedBridgingFeatureMap(BaseFeatureMap):
    """Clustered Differential Rotation with Correlation-Enhanced Bridging feature map.

    This feature map processes an 80-dimensional PCA-reduced input by partitioning it evenly into 10 groups,
    assigning each block (of 8 features) to a dedicated qubit. For each qubit j (0 ≤ j < 10), an 8-layer fixed
    rotation sequence is applied in the following order:
      R_Y, R_Z, R_Y, R_Z, R_X, R_Y, R_Z, R_Y.
    Each rotation angle is scaled by a fixed factor α₍j,k₎, where these factors are derived from robust statistical
    measures (such as the median absolute deviation) on the PCA data and then normalized to an optimal range
    to mitigate gate errors and hardware noise.

    After the local encoding stage, two entanglement layers are applied:
      1. A local ring entanglement (U_ring) is implemented via CNOT gates between adjacent qubits (with wrap-around),
         capturing immediate local correlations.
      2. A hierarchical bridging operator (U_bridge^hier) is then applied to connect clusters of qubits.
         Here, a simple clustering is performed based on the PCA variance values: qubits with variances above the
         median form one cluster and those below form the other. The pivotal (i.e. highest variance) qubit in
         each cluster is selected, and a bridging CNOT gate is applied between these two centroids, thus integrating
         global feature information in a robust, noise-mitigated manner.

    Overall, the unitary transformation is given by:
      |Φ(x)⟩ = U_bridge^hier · U_ring · [ ⨂₍j=1₎¹⁰ ( R_Y(α₍j,1₎·x₍8(j-1)+1₎) · R_Z(α₍j,2₎·x₍8(j-1)+2₎) ·
               R_Y(α₍j,3₎·x₍8(j-1)+3₎) · R_Z(α₍j,4₎·x₍8(j-1)+4₎) · R_X(α₍j,5₎·x₍8(j-1)+5₎) ·
               R_Y(α₍j,6₎·x₍8(j-1)+6₎) · R_Z(α₍j,7₎·x₍8(j-1)+7₎) · R_Y(α₍j,8₎·x₍8(j-1)+8₎) ) ] |0⟩^(⊗10).

    Attributes:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factors (np.ndarray): A (10 x 8) array containing the fixed scaling factors α₍j,k₎ for each qubit and gate.
            If not provided, each row defaults to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
      - pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance (or robust statistic)
            for each qubit. Default is np.linspace(1.0, 0.1, n_qubits).
    """

    def __init__(self, n_qubits: int = 10, 
                 scaling_factors: np.ndarray = None, 
                 pca_variances: np.ndarray = None) -> None:
        """Initialize the Clustered Differential Rotation with Correlation-Enhanced Bridging feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors. If None, defaults to
                tiling [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03] for all qubits.
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance (or median absolute deviation)
                for each qubit. If None, defaults to np.linspace(1.0, 0.1, n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features are evenly divided among 10 qubits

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

        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            pca_variances = np.array(pca_variances)
            if pca_variances.ndim != 1 or pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must be a 1D array of length {n_qubits}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit consists of three stages:
          1. Local Encoding: The input x (of length 80) is partitioned into 10 blocks of 8 features. On qubit j,
             the following rotations are applied in sequence:
               - R_Y(α_{j,1} * x[8*j + 0])
               - R_Z(α_{j,2} * x[8*j + 1])
               - R_Y(α_{j,3} * x[8*j + 2])
               - R_Z(α_{j,4} * x[8*j + 3])
               - R_X(α_{j,5} * x[8*j + 4])
               - R_Y(α_{j,6} * x[8*j + 5])
               - R_Z(α_{j,7} * x[8*j + 6])
               - R_Y(α_{j,8} * x[8*j + 7])
          2. Local Ring Entanglement (U_ring): Apply CNOT gates between each qubit and its successor (with wrap-around).
          3. Hierarchical Bridging (U_bridge^hier): Partition the qubits into two clusters based on the median of
             pca_variances. In each cluster, identify the qubit with the maximum variance (the pivotal qubit) and
             apply a bridging CNOT gate between these two pivotal qubits.
        
        Args:
            x (np.ndarray): The input vector of shape (80,).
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

        # Stage 2: Local Ring Entanglement
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Stage 3: Hierarchical Bridging
        # Partition qubits into two clusters based on median PCA variance
        median_variance = np.median(self.pca_variances)
        cluster1 = [j for j in range(self.n_qubits) if self.pca_variances[j] >= median_variance]
        cluster2 = [j for j in range(self.n_qubits) if self.pca_variances[j] < median_variance]

        # If both clusters are non-empty, identify the pivotal qubit (with highest variance) in each
        if len(cluster1) > 0 and len(cluster2) > 0:
            pivotal1 = cluster1[0]
            for j in cluster1:
                if self.pca_variances[j] > self.pca_variances[pivotal1]:
                    pivotal1 = j
            pivotal2 = cluster2[0]
            for j in cluster2:
                if self.pca_variances[j] > self.pca_variances[pivotal2]:
                    pivotal2 = j
            # Apply a bridging CNOT between the pivotal qubits
            qml.CNOT(wires=[pivotal1, pivotal2])
        else:
            # Fallback: if clustering fails, connect the qubit with maximum variance to all others
            hub = int(np.argmax(self.pca_variances))
            for j in range(self.n_qubits):
                if j != hub:
                    qml.CNOT(wires=[hub, j])
