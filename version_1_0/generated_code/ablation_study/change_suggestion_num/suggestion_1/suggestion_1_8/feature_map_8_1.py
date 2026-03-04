import numpy as np
import pennylane as qml
from typing import Optional, List
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from sklearn.cluster import AgglomerativeClustering


class SeedFeatureMap(BaseFeatureMap):
    """
    Simplified Covariance-Reordered Global Feature Map

    In this feature map, the 80-dimensional PCA-reduced input is first analyzed using a precomputed covariance
    matrix to group features with high mutual correlations. Within each group (segment), the features are reordering
    (using a permutation τ) so that strongly correlated features are placed adjacent to each other. The reordered features
    are then assigned to qubits in a cyclic manner (using i mod Q, where Q is the number of qubits) and encoded via a
    rotation gate with angle π·x, with the rotation axis chosen cyclically among Rz, Rx, and Ry (i mod 3: 0 -> Rz, 1 -> Rx,
    2 -> Ry). Finally, a global ring entanglement layer consisting of CNOT gates connecting each qubit to its neighbor in a closed
    loop is applied. 

    Optional calibration of rotation angles or qubit assignment can be implemented externally based on device-specific noise profiles.
    
    Note: Although the design is independent of the number of qubits, this implementation will be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_segments: int = 4, correlation_threshold: float = 0.0, 
                 covariance_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Simplified Covariance-Reordered Global Feature Map.
        
        Args:
            n_qubits (int): Number of qubits available for the circuit (e.g., 10 for a 10-qubit simulator).
            n_segments (int, optional): Number of segments to partition the 80 features based on the covariance matrix.
                Default is 4.
            correlation_threshold (float, optional): Threshold to filter out weak correlations when reordering features.
                Any covariance entry with absolute value below this threshold is set to 0. Default is 0.0 (no thresholding).
            covariance_matrix (Optional[np.ndarray], optional): A precomputed 80x80 covariance matrix for the features.
                If provided, it is used for adaptive segmentation and reordering. If not provided, natural ordering is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80
        self.n_segments: int = n_segments
        self.correlation_threshold: float = correlation_threshold

        # Determine the feature reordering permutation based on the covariance matrix if provided
        if covariance_matrix is not None:
            if covariance_matrix.shape != (self.total_features, self.total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            # Apply thresholding to filter out weak correlations if needed
            cov_matrix = np.copy(covariance_matrix)
            if self.correlation_threshold > 0.0:
                cov_matrix = np.where(np.abs(cov_matrix) >= self.correlation_threshold, cov_matrix, 0.0)

            # Use each feature's covariance vector (row) as its representation for clustering
            clustering = AgglomerativeClustering(n_clusters=self.n_segments, linkage='ward')
            labels = clustering.fit_predict(cov_matrix)
            segments_dict = {}
            for idx, label in enumerate(labels):
                segments_dict.setdefault(label, []).append(idx)

            # Within each segment, order features by the sum of absolute covariance values with other features in the same segment
            self.permutation: List[int] = []
            for label in sorted(segments_dict.keys()):
                seg = segments_dict[label]
                if len(seg) > 1:
                    # Order in descending order of total correlation within the segment
                    ordered_seg = sorted(seg, key=lambda i: np.sum(np.abs(cov_matrix[i, seg])), reverse=True)
                else:
                    ordered_seg = seg
                self.permutation.extend(ordered_seg)
        else:
            # If no covariance matrix is provided, use natural ordering
            self.permutation = list(range(self.total_features))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Covariance-Reordered Global Feature Map.
        
        The circuit is constructed as follows:
          1. Encoding: The 80 input features are reordered according to the precomputed permutation (τ) and then encoded onto
             qubits using rotation gates. The rotation angle for each feature is π multiplied by the feature value.
             The rotation axis cycles by index: Rz if i mod 3 = 0, Rx if i mod 3 = 1, and Ry if i mod 3 = 2. The qubit assignment
             is done cyclically based on (i mod Q), where Q is the number of qubits.
          2. Global Entanglement: After all features are encoded, a closed ring entanglement layer is applied using CNOT gates
             connecting each qubit to its neighbor.
        
        Args:
            x (np.ndarray): Input 80-dimensional data array (PCA-reduced and normalized).
        """
        # Encoding layer: Reorder and encode each feature
        for i in range(self.total_features):
            feature_idx = self.permutation[i]
            angle: float = np.pi * float(x[feature_idx])
            qubit: int = i % self.n_qubits
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

        # Global ring entanglement: Apply CNOT gates in a closed loop
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        return
