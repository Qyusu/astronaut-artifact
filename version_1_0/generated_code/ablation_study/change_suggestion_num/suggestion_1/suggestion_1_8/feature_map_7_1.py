import numpy as np
import pennylane as qml
from typing import Optional, List
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# New import for clustering, which will help in adaptive segmentation based on the covariance matrix
from sklearn.cluster import AgglomerativeClustering


class SeedFeatureMap(BaseFeatureMap):
    """
    Streamlined Covariance-Reordered Global Feature Map

    In this feature map, the 80-dimensional input is first segmented adaptively using a robust, precomputed covariance
    matrix. Within each segment, features are reordered using a covariance-based criterion so that strongly correlated
    features are adjacent. The segments are concatenated to form a global ordering. Each feature in the global order is
    encoded on a qubit via a fixed rotation gate R, with angle θ = α * x, where α is a tunable scaling factor (default π)
    and the rotation axis cycles sequentially among Rz, Rx, and Ry. Qubits are assigned using a cyclic data re-uploading
    scheme, and a global ring entanglement layer (via a closed chain of CNOT gates) is applied at the end.

    The overall unitary implemented is U(x) = U_ent * U_enc(x), where U_enc(x) = ∏_{i=1}^{80} R_{a(i)}(α * x_{τ(i)}) and
    U_ent is the global ring entanglement.
    """

    def __init__(self, n_qubits: int, n_segments: int = 4, alpha: float = np.pi, covariance_matrix: Optional[np.ndarray] = None) -> None:
        """
        Initialize the Streamlined Covariance-Reordered Global Feature Map.

        Args:
            n_qubits (int): Number of qubits (for example, 10 for a 10-qubit simulator).
            n_segments (int, optional): Number of segments to partition the 80 features into. Default is 4.
            alpha (float, optional): Scaling factor for the rotation angle. Default is π.
            covariance_matrix (Optional[np.ndarray], optional): A robustly computed 80x80 covariance matrix for the 80 features.
                If provided, it is used for adaptive segmentation and reordering. If not provided, the features are evenly
                partitioned without additional reordering.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_segments: int = n_segments
        self.alpha: float = alpha
        self.total_features: int = 80

        # Prepare the global ordering of features based on segmentation and covariance-based reordering
        if covariance_matrix is not None:
            if covariance_matrix.shape != (self.total_features, self.total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            
            # Use Agglomerative Clustering to segment the features into n_segments
            clustering = AgglomerativeClustering(n_clusters=self.n_segments, linkage='ward')
            # Each feature is represented by its covariance vector
            labels = clustering.fit_predict(covariance_matrix)
            segments = {}
            for idx, label in enumerate(labels):
                segments.setdefault(label, []).append(idx)

            # Reorder features within each segment based on the sum of absolute covariances
            self.segments: List[List[int]] = []
            for label in sorted(segments.keys()):
                seg = segments[label]
                if len(seg) > 1:
                    # For each feature in the segment, calculate the sum of absolute covariances with other features in the same segment
                    ordered_seg = sorted(seg, key=lambda i: np.sum(np.abs(covariance_matrix[i, seg])), reverse=True)
                else:
                    ordered_seg = seg
                self.segments.append(ordered_seg)
        else:
            # If no covariance matrix is provided, evenly partition the features with their natural ordering
            base_order = list(range(self.total_features))
            self.segments = []
            segment_size: int = self.total_features // self.n_segments
            remainder: int = self.total_features % self.n_segments
            start: int = 0
            for i in range(self.n_segments):
                extra: int = 1 if i < remainder else 0
                end: int = start + segment_size + extra
                self.segments.append(base_order[start:end])
                start = end

        # Create the global ordering by concatenating the segments in order
        self.global_order: List[int] = []
        for segment in self.segments:
            self.global_order.extend(segment)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Streamlined Covariance-Reordered Global Feature Map.

        The procedure is as follows:
          1. Reorder the 80 features according to the global ordering computed from the segmentation and
             covariance-based reordering.
          2. For each feature in the global order, map it to a qubit via a cyclic scheme and apply a rotation gate with
             angle θ = alpha * x[τ(i)]. The rotation gate is chosen cyclically among Rz, Rx, and Ry based on the index modulo 3.
          3. Apply a global ring entanglement layer via CNOT gates connecting each qubit to its neighbor in a closed chain.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Encoding: apply rotation gates based on the reordered features
        for i, feature_idx in enumerate(self.global_order):
            angle: float = self.alpha * float(x[feature_idx])
            qubit: int = i % self.n_qubits
            # Choose rotation gate based on the order modulo 3
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:  # i % 3 == 2
                qml.RY(phi=angle, wires=[qubit])

        # Global entanglement: create a ring of CNOT gates connecting neighboring qubits
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        return
