import numpy as np
import pennylane as qml
from typing import Optional, List
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from sklearn.cluster import AgglomerativeClustering


class SeedFeatureMap(BaseFeatureMap):
    """
    Cyclic Data Reuploading Covariance Feature Map

    This feature map adaptively segments the 80-dimensional PCA-reduced input using covariance analysis
    to group features with strong mutual correlations. Within each segment, features are reordered so that
    highly correlated features are adjacent. The reordered features are encoded onto qubits in a cyclic manner
    (assignment by i mod Q, where Q = number of qubits) using a fixed scaling parameter α (default π/4) such that
    a rotation gate is applied with the rotation angle α · x, where the rotation axis is chosen cyclically among
    Rz, Rx, and Ry (i mod 3: 0 → Rz, 1 → Rx, 2 → Ry). 

    The encoding is performed in two rounds. In each round, after encoding, a global ring entanglement layer is
    applied which consists of a closed chain of CNOT gates connecting each qubit to its neighbor.

    The overall circuit is given by:
      U(x) = U_ent · U_enc(x) · U_ent · U_enc(x)

    Note: Although the design itself is independent of the number of qubits, it will be executed on a 10-qubit simulator.
    
    Hyperparameters:
      - n_qubits: number of qubits
      - alpha: scaling parameter for rotation angles (default π/4)
      - n_segments: number of segments for covariance clustering (default 4)
      - correlation_threshold: threshold for weak correlations in the covariance matrix (default 0.0)
      - covariance_matrix: Optional 80x80 covariance matrix computed from the training data
    """

    def __init__(self, n_qubits: int, alpha: float = np.pi/4, n_segments: int = 4, 
                 correlation_threshold: float = 0.0, covariance_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Cyclic Data Reuploading Covariance Feature Map.
        
        Args:
            n_qubits (int): Number of qubits available for the circuit.
            alpha (float, optional): Scaling parameter for rotation angles. Default is π/4.
            n_segments (int, optional): Number of segments to group the features based on covariance analysis. Default is 4.
            correlation_threshold (float, optional): Threshold to filter out weak correlations in the covariance matrix.
                Entries with absolute covariance below this threshold are set to 0. Default is 0.0 (no thresholding).
            covariance_matrix (Optional[np.ndarray], optional): A precomputed 80x80 covariance matrix used for adaptive segmentation.
                If provided, it is used to determine the feature reordering permutation. If not provided, natural ordering is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80
        self.alpha: float = alpha
        self.n_segments: int = n_segments
        self.correlation_threshold: float = correlation_threshold

        # Determine the feature reordering permutation (tau) using the covariance matrix if provided
        if covariance_matrix is not None:
            if covariance_matrix.shape != (self.total_features, self.total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            # Apply thresholding if needed
            cov_matrix = np.copy(covariance_matrix)
            if self.correlation_threshold > 0.0:
                cov_matrix = np.where(np.abs(cov_matrix) >= self.correlation_threshold, cov_matrix, 0.0)

            # Cluster features into segments using Agglomerative Clustering
            clustering = AgglomerativeClustering(n_clusters=self.n_segments, linkage='ward')
            labels = clustering.fit_predict(cov_matrix)
            segments_dict = {}
            for idx, label in enumerate(labels):
                segments_dict.setdefault(label, []).append(idx)

            # Within each segment, reorder features by descending total absolute correlation within the segment
            self.permutation: List[int] = []
            for label in sorted(segments_dict.keys()):
                segment_indices = segments_dict[label]
                if len(segment_indices) > 1:
                    ordered_segment = sorted(segment_indices, key=lambda i: np.sum(np.abs(cov_matrix[i, segment_indices])), reverse=True)
                else:
                    ordered_segment = segment_indices
                self.permutation.extend(ordered_segment)
        else:
            # If no covariance matrix is provided, use natural ordering
            self.permutation = list(range(self.total_features))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Data Reuploading Covariance Feature Map.
        
        The circuit is built in two rounds. Each round consists of an encoding layer followed by a global entanglement layer.
        
        Encoding Layer (per round):
          - For each feature (after reordering via permutation τ), compute angle = α * x[τ(i)].
          - The rotation gate applied is chosen cyclically: Rz if i mod 3 = 0; Rx if i mod 3 = 1; Ry if i mod 3 = 2.
          - The feature is encoded on qubit q = (i mod n_qubits).
        
        Global Entanglement Layer (per round):
          - Apply a ring of CNOT gates that connect each qubit to its neighbor, forming a closed loop.
        
        The overall circuit is:
          U(x) = U_ent · U_enc(x) · U_ent · U_enc(x)
        
        Args:
            x (np.ndarray): Input data array of shape (80,), with values normalized to [0, 1].
        """
        # First round of encoding and entanglement
        self._apply_encoding(x)
        self._apply_global_entanglement()

        # Second round of encoding and entanglement (data reuploading)
        self._apply_encoding(x)
        self._apply_global_entanglement()

        return

    def _apply_encoding(self, x: np.ndarray) -> None:
        """Apply the encoding layer: reorder features and encode them onto qubits using rotation gates."""
        for i in range(self.total_features):
            # Get the reordered feature index
            feature_idx: int = self.permutation[i]
            # Compute rotation angle using fixed scaling parameter alpha
            angle: float = self.alpha * float(x[feature_idx])
            # Determine qubit assignment in a cyclic manner
            qubit: int = i % self.n_qubits
            # Choose rotation gate based on the index (cyclic among Rz, Rx, Ry)
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

    def _apply_global_entanglement(self) -> None:
        """Apply a ring entanglement layer by connecting each qubit to its neighbor with CNOT gates."""
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
