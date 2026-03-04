import numpy as np
import pennylane as qml
from typing import Optional, List
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from sklearn.cluster import AgglomerativeClustering, SpectralClustering


class DualScaleReuploadingFeatureMap(BaseFeatureMap):
    """
    Dual-Scale Reuploading with Alternating Ring-Tree Entanglement Feature Map

    This feature map adaptively segments and reorders an 80-dimensional input using covariance analysis.
    In Round 1, reordered features are encoded using rotation gates with an angle (π/4)·x, where the rotation axis
    cycles among Rz, Rx, and Ry and qubits are assigned in a cyclic manner (q = i mod n_qubits). A global ring entanglement
    layer (a closed chain of CNOT gates) is applied afterward.
    In Round 2, the same features are reuploaded with a higher scaling factor (π/2)·x and a fixed binary tree
    entanglement layer is applied. The binary tree uses parent-child connections (if a child exists, a CNOT gate is
    applied between the parent and the child), forming a hierarchical structure with minimal circuit depth.
    Overall, the circuit is constructed as:
      U(x) = U_tree · U_enc^(2)(x) · U_ring · U_enc^(1)(x)

    The class supports specifying a covariance matrix for adaptive segmentation and clustering via either a 
    spectral or agglomerative method.
    """

    def __init__(self, n_qubits: int, alpha1: float = np.pi/4, alpha2: float = np.pi/2, n_segments: int = 4,
                 correlation_threshold: float = 0.0, covariance_matrix: Optional[np.ndarray] = None,
                 cluster_method: str = 'spectral') -> None:
        """
        Initialize the Dual-Scale Reuploading with Alternating Ring-Tree Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits available.
            alpha1 (float, optional): Scaling factor for Round 1 encoding (default π/4).
            alpha2 (float, optional): Scaling factor for Round 2 encoding (default π/2).
            n_segments (int, optional): Number of segments for adaptive clustering (default 4).
            correlation_threshold (float, optional): Threshold for filtering weak correlations (default 0.0).
            covariance_matrix (Optional[np.ndarray], optional): Precomputed 80x80 covariance matrix for reordering features.
            cluster_method (str, optional): Clustering method to use ('spectral' or 'agglomerative', default 'spectral').
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.n_segments: int = n_segments
        self.correlation_threshold: float = correlation_threshold
        self.cluster_method: str = cluster_method.lower()

        # Compute the reordering permutation τ based on covariance analysis if a covariance_matrix is provided.
        if covariance_matrix is not None:
            if covariance_matrix.shape != (self.total_features, self.total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            cov_matrix = np.copy(covariance_matrix)
            if self.correlation_threshold > 0.0:
                cov_matrix = np.where(np.abs(cov_matrix) >= self.correlation_threshold, cov_matrix, 0.0)
            if self.cluster_method == 'spectral':
                # Use spectral clustering with a precomputed similarity matrix
                similarity = np.abs(cov_matrix)
                clustering = SpectralClustering(n_clusters=self.n_segments, affinity='precomputed',
                                                assign_labels='kmeans', random_state=42)
                labels = clustering.fit_predict(similarity)
            else:
                # Use Agglomerative Clustering with Ward linkage
                clustering = AgglomerativeClustering(n_clusters=self.n_segments, linkage='ward')
                labels = clustering.fit_predict(cov_matrix)

            # Group features by cluster and order within each cluster by total absolute correlation
            segments: dict = {}
            for idx, label in enumerate(labels):
                segments.setdefault(label, []).append(idx)
            self.permutation: List[int] = []
            for label in sorted(segments.keys()):
                seg_indices = segments[label]
                if len(seg_indices) > 1:
                    ordered_seg = sorted(seg_indices, key=lambda i: np.sum(np.abs(cov_matrix[i, seg_indices])),
                                         reverse=True)
                else:
                    ordered_seg = seg_indices
                self.permutation.extend(ordered_seg)
        else:
            # If no covariance matrix is provided, use natural ordering
            self.permutation = list(range(self.total_features))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Scale Reuploading with Alternating Ring-Tree Entanglement Feature Map.

        The circuit sequence is:
          1. Round 1 Encoding: Encode features with rotation gates using angle (π/4)*x based on reordering permutation and cyclic qubit assignment.
          2. Ring Entanglement Layer: Apply a closed chain of CNOT gates between adjacent qubits.
          3. Round 2 Encoding: Reupload features using rotation gates with angle (π/2)*x.
          4. Tree Entanglement Layer: Apply a binary tree entanglement structure via CNOT gates (parent to child connections).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        # Round 1 Encoding with scaling factor alpha1
        self._apply_encoding(x, scaling=self.alpha1)

        # Apply Ring Entanglement Layer
        self._apply_ring_entanglement()

        # Round 2 Encoding with scaling factor alpha2
        self._apply_encoding(x, scaling=self.alpha2)

        # Apply Tree Entanglement Layer
        self._apply_tree_entanglement()

    def _apply_encoding(self, x: np.ndarray, scaling: float) -> None:
        """
        Encode the input features onto qubits via rotation gates.

        For each feature in the reordered order (defined by permutation τ), compute the rotation angle as scaling * x[τ(i)].
        Assign the feature to a qubit in a cyclic manner (qubit = i mod n_qubits) and select the rotation gate cyclically:
          - Rz if i mod 3 == 0
          - Rx if i mod 3 == 1
          - Ry if i mod 3 == 2

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
            scaling (float): Scaling factor for the rotation angle (π/4 for Round 1, π/2 for Round 2).
        """
        for i in range(self.total_features):
            feature_idx: int = self.permutation[i]
            angle: float = scaling * float(x[feature_idx])
            qubit: int = i % self.n_qubits  # cyclic assignment
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

    def _apply_ring_entanglement(self) -> None:
        """Apply a ring entanglement layer using a closed chain of CNOT gates connecting adjacent qubits."""
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_tree_entanglement(self) -> None:
        """
        Apply a binary tree entanglement layer to introduce hierarchical interactions.

        For each qubit acting as a parent, if a left child (2*i+1) or right child (2*i+2) exists, apply a CNOT gate from the parent to that child.
        This produces a fixed tree structure that minimizes circuit depth.
        """
        for parent in range(self.n_qubits):
            left: int = 2 * parent + 1
            right: int = 2 * parent + 2
            if left < self.n_qubits:
                qml.CNOT(wires=[parent, left])
            if right < self.n_qubits:
                qml.CNOT(wires=[parent, right])
