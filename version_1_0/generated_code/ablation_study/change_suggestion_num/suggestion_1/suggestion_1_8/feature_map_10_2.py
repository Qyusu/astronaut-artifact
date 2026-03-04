import numpy as np
import pennylane as qml
from typing import Optional, List
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports for adaptive segmentation and clustering
from sklearn.cluster import AgglomerativeClustering, SpectralClustering


class HybridTripleReuploadingFeatureMap(BaseFeatureMap):
    """
    Hybrid Triple Reuploading with Star-Hybrid Entanglement Feature Map

    This feature map implements three encoding rounds with increasing scaling factors:
      - Round 1: Features are encoded with a scaling factor of π/8 and followed by a star entanglement layer.
      - Round 2: Features are reuploaded with a scaling factor of π/4 and followed by a hybrid entanglement layer (ring plus additional star-like aux connections).
      - Round 3: Features are encoded with a scaling factor of π/2 and then followed by a ring entanglement layer.

    The 80-dimensional input is first reordered via an adaptive covariance-based segmentation so that strongly correlated features
    are positioned adjacently (according to a permutation τ). Each feature x_{τ(i)} is encoded onto a qubit selected by
    (i mod n_qubits) using a cyclic rotation gate (Rz if i mod 3 == 0, Rx if i mod 3 == 1, Ry if i mod 3 == 2) with an
    angle given by α * x_{τ(i)} where α is the scaling factor of the corresponding round.
    
    Entanglement layers:
      - U_star (Round 1): A star entanglement from a central qubit (wire 1) to all others via CNOT gates.
      - U_hybrid (Round 2): A hybrid entanglement comprising a ring layer (closed chain of CNOTs) and additional auxiliary
        CNOTs from the central qubit to selected peripheral qubits.
      - U_ring (Round 3): A conventional ring entanglement layer.

    The overall circuit is constructed as:
      U(x) = U_ring^(3) · U_enc^(3)(x) · U_hybrid · U_enc^(2)(x) · U_star · U_enc^(1)(x)
    """

    def __init__(self, n_qubits: int, 
                 alpha1: float = np.pi/8, 
                 alpha2: float = np.pi/4, 
                 alpha3: float = np.pi/2,
                 n_segments: int = 4, 
                 correlation_threshold: float = 0.0,
                 covariance_matrix: Optional[np.ndarray] = None, 
                 cluster_method: str = 'spectral') -> None:
        """
        Initialize the Hybrid Triple Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits available (e.g., 10 for the simulator).
            alpha1 (float, optional): Scaling factor for Round 1 encoding (default π/8).
            alpha2 (float, optional): Scaling factor for Round 2 encoding (default π/4).
            alpha3 (float, optional): Scaling factor for Round 3 encoding (default π/2).
            n_segments (int, optional): Number of segments for adaptive clustering (default 4).
            correlation_threshold (float, optional): Threshold to filter weak correlations (default 0.0).
            covariance_matrix (Optional[np.ndarray], optional): An 80x80 covariance matrix for feature reordering.
            cluster_method (str, optional): Clustering method ('spectral' or 'agglomerative', default 'spectral').
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.alpha3: float = alpha3
        self.n_segments: int = n_segments
        self.correlation_threshold: float = correlation_threshold
        self.cluster_method: str = cluster_method.lower()

        # Determine the permutation τ based on covariance analysis if a covariance matrix is provided
        if covariance_matrix is not None:
            if covariance_matrix.shape != (self.total_features, self.total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            cov_matrix = np.copy(covariance_matrix)
            if self.correlation_threshold > 0.0:
                cov_matrix = np.where(np.abs(cov_matrix) >= self.correlation_threshold, cov_matrix, 0.0)
            
            if self.cluster_method == 'spectral':
                similarity = np.abs(cov_matrix)
                clustering = SpectralClustering(n_clusters=self.n_segments, affinity='precomputed',
                                                assign_labels='kmeans', random_state=42)
                labels = clustering.fit_predict(similarity)
            else:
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
            # If no covariance matrix is provided, use the natural ordering
            self.permutation = list(range(self.total_features))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Triple Reuploading with Star-Hybrid Entanglement Feature Map.

        The circuit is built in three rounds:
          Round 1: Encode features with scaling α1 = π/8 and apply a star entanglement layer (central qubit connected to all others).
          Round 2: Encode features with scaling α2 = π/4 and apply a hybrid entanglement layer composed of a ring layer and
                   additional auxiliary star-like connections.
          Round 3: Encode features with scaling α3 = π/2 and apply a ring entanglement layer.

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized to [0, 1].
        """
        # Round 1: Encoding and Star Entanglement
        self._apply_encoding(x, scaling=self.alpha1)
        self._apply_star_entanglement()

        # Round 2: Encoding and Hybrid Entanglement (Ring + Auxiliary connections)
        self._apply_encoding(x, scaling=self.alpha2)
        self._apply_ring_entanglement()
        self._apply_auxiliary_entanglement()

        # Round 3: Encoding and Ring Entanglement
        self._apply_encoding(x, scaling=self.alpha3)
        self._apply_ring_entanglement()

    def _apply_encoding(self, x: np.ndarray, scaling: float) -> None:
        """
        Encode the input features onto qubits using rotation gates.

        For each feature in the reordered order (via permutation τ), the rotation angle is computed as:
            angle = scaling * x[τ(i)]
        The feature is assigned to a qubit using a cyclic assignment (qubit = i mod n_qubits), and the rotation gate
        is chosen cyclically:
            - Rz if i mod 3 == 0
            - Rx if i mod 3 == 1
            - Ry if i mod 3 == 2

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
            scaling (float): Scaling factor (π/8, π/4, or π/2) for the encoding.
        """
        for i in range(self.total_features):
            feature_idx: int = self.permutation[i]
            angle: float = scaling * float(x[feature_idx])
            qubit: int = i % self.n_qubits
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

    def _apply_star_entanglement(self) -> None:
        """
        Apply the star entanglement layer.

        The central qubit is chosen as wire 1. A CNOT gate is applied from the central qubit to every other qubit.
        """
        central: int = 1
        for q in range(self.n_qubits):
            if q != central:
                qml.CNOT(wires=[central, q])

    def _apply_ring_entanglement(self) -> None:
        """
        Apply the ring entanglement layer using a closed chain of CNOT gates.

        For each qubit q, a CNOT gate is applied with control q and target ((q + 1) mod n_qubits).
        """
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_auxiliary_entanglement(self) -> None:
        """
        Apply auxiliary entanglement for the hybrid layer in Round 2.

        In addition to the ring entanglement, this layer adds extra CNOT gates from the central qubit to selected peripheral
        qubits to enhance central connectivity.

        For example, with central qubit set as 1, additional CNOTs are applied from qubit 1 to qubits 3, 5, and 7 if they
        exist in the system.
        """
        central: int = 1
        # Define a fixed set of target qubits for extra connectivity
        additional_targets: List[int] = []
        for candidate in [3, 5, 7]:
            if candidate < self.n_qubits:
                additional_targets.append(candidate)
        
        for target in additional_targets:
            qml.CNOT(wires=[central, target])
