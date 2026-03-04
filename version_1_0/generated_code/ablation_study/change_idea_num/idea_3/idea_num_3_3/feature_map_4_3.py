import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ClusteredVarianceWeightedAlternatingMap(BaseFeatureMap):
    """Clustered Variance‐Weighted Alternating Map feature map.

    This feature map processes an 80-dimensional input (after PCA) by partitioning the features into 10 blocks,
    each with 8 features that are encoded onto a single qubit. For each qubit j (0 ≤ j ≤ 9), an 8-gate rotation
    sequence is applied in the following order:
      R_Y(α_{j,1} * x_{8*j + 1}),
      R_Z(α_{j,2} * x_{8*j + 2}),
      R_Y(α_{j,3} * x_{8*j + 3}),
      R_X(α_{j,4} * x_{8*j + 4}),
      R_Y(α_{j,5} * x_{8*j + 5}),
      R_Z(α_{j,6} * x_{8*j + 6}),
      R_Y(α_{j,7} * x_{8*j + 7}),
      R_Z(α_{j,8} * x_{8*j + 8}).
    The scaling factors α_{j,k} are fixed and derived from PCA variance rankings, ensuring a non-trainable, linear
    encoding of the data.

    For entanglement, the 10 qubits are grouped into two clusters. For example, cluster 1 may consist of qubits 0–4
    and cluster 2 of qubits 5–9. Within each cluster, a local ring entanglement is applied using CNOT gates to
    capture fine-grained feature interactions. Then, a bridging operator connects the pivotal (highest-variance)
    qubit from cluster 1 to the pivotal qubit from cluster 2, integrating global information.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        scaling_factors (np.ndarray): A (10 x 8) matrix containing fixed scaling factors α_{j,k} for each qubit and rotation.
            If None, a default matrix is used, with each row set to [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03].
        pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variance for each qubit.
            These values are used to select the pivotal qubits in each cluster. If None, defaults to a linear
            spacing from 1.0 to 0.1.
    """
    def __init__(self, n_qubits: int = 10, scaling_factors: np.ndarray = None, pca_variances: np.ndarray = None) -> None:
        """Initialize the Clustered Variance‐Weighted Alternating Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            scaling_factors (np.ndarray): A (n_qubits x 8) array of fixed scaling factors. If None, defaults to tiling
                [1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03] for each qubit.
            pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variances for each qubit.
                If None, defaults to np.linspace(1.0, 0.1, n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.features_per_qubit = 8  # 80 features divided equally among 10 qubits

        if scaling_factors is None:
            default_factors = np.array([1.0, 0.95, 1.05, 1.0, 1.1, 1.0, 0.97, 1.03])
            self.scaling_factors = np.tile(default_factors, (n_qubits, 1))
        else:
            if scaling_factors.shape != (n_qubits, self.features_per_qubit):
                raise ValueError(f"scaling_factors must have shape ({n_qubits}, {self.features_per_qubit}), but got {scaling_factors.shape}")
            self.scaling_factors = scaling_factors

        if pca_variances is None:
            self.pca_variances = np.linspace(1.0, 0.1, n_qubits)
        else:
            if pca_variances.shape[0] != n_qubits:
                raise ValueError(f"pca_variances must have length {n_qubits}, but got {pca_variances.shape[0]}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Clustered Variance‐Weighted Alternating Map feature map.
        
        The circuit consists of three stages:
          1. Local Encoding:
             The 80-dimensional input x is partitioned into 10 blocks of 8 features. For each qubit j, the following rotation
             sequence is applied (with base index = 8 * j):
               - R_Y( scaling_factors[j,0] * x[base + 0] )
               - R_Z( scaling_factors[j,1] * x[base + 1] )
               - R_Y( scaling_factors[j,2] * x[base + 2] )
               - R_X( scaling_factors[j,3] * x[base + 3] )
               - R_Y( scaling_factors[j,4] * x[base + 4] )
               - R_Z( scaling_factors[j,5] * x[base + 5] )
               - R_Y( scaling_factors[j,6] * x[base + 6] )
               - R_Z( scaling_factors[j,7] * x[base + 7] )
          2. Local Ring Entanglement within Clusters:
             The qubits are divided into two clusters. For example, cluster 1 comprises qubits 0–4 and cluster 2 comprises
             qubits 5–9. Within each cluster, a ring of CNOT gates is applied between adjacent qubits with wrap-around.
          3. Global Bridging Between Clusters:
             In each cluster, the qubit with the highest PCA variance is selected as the pivotal qubit. A CNOT gate
             is applied to connect the pivotal qubit from cluster 1 to that from cluster 2.
        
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
            qml.RX(phi=self.scaling_factors[j, 3] * x[base + 3], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 4] * x[base + 4], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 5] * x[base + 5], wires=[j])
            qml.RY(phi=self.scaling_factors[j, 6] * x[base + 6], wires=[j])
            qml.RZ(phi=self.scaling_factors[j, 7] * x[base + 7], wires=[j])
        
        # Stage 2: Local Ring Entanglement within Clusters
        cluster1 = list(range(0, self.n_qubits // 2))
        cluster2 = list(range(self.n_qubits // 2, self.n_qubits))

        # Ring entanglement for cluster 1
        for i in range(len(cluster1)):
            control = cluster1[i]
            target = cluster1[(i + 1) % len(cluster1)]
            qml.CNOT(wires=[control, target])

        # Ring entanglement for cluster 2
        for i in range(len(cluster2)):
            control = cluster2[i]
            target = cluster2[(i + 1) % len(cluster2)]
            qml.CNOT(wires=[control, target])
        
        # Stage 3: Global Bridging Between Clusters
        # Identify the pivotal qubit in cluster 1 (with maximum variance)
        pivotal_cluster1 = cluster1[np.argmax(self.pca_variances[cluster1])]
        # Identify the pivotal qubit in cluster 2 (with maximum variance)
        pivotal_cluster2 = cluster2[np.argmax(self.pca_variances[cluster2])]
        # Apply bridging CNOT between the pivotal qubits
        qml.CNOT(wires=[pivotal_cluster1, pivotal_cluster2])
