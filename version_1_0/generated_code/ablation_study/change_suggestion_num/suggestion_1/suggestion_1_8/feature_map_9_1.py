import numpy as np
import pennylane as qml
from typing import Optional, List
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from sklearn.cluster import AgglomerativeClustering, SpectralClustering


class MultiScaleReuploadingFeatureMap(BaseFeatureMap):
    """
    Multi-Scale Reuploading with Alternating Ring-Star Entanglement Feature Map

    This feature map processes an 80-dimensional input via covariance-based adaptive segmentation
    enhanced with robust clustering techniques to group features with strong mutual correlations.
    A refined permutation τ is computed to reorder the features so that highly correlated groups
    are arranged contiguously. In Round 1, features are encoded using rotation gates with an angle
    (π/4)*x_{τ(i)} where the rotation axis cycles among Rz, Rx, and Ry. A global ring entanglement
    layer (a closed loop of CNOT gates) is then applied. Optionally, a dynamical decoupling layer can
    be inserted to mitigate decoherence. In Round 2, the features are reuploaded with a higher scaling
    factor (π/2)*x_{τ(i)} and a star entanglement layer is applied in which a central qubit (qubit 1) is
    entangled with all other qubits.

    Overall, the circuit is constructed as:
      U(x) = U_star · U_enc^(2)(x) · [U_dd] · U_ring · U_enc^(1)(x)

    Hyperparameters:
      - n_qubits: Number of qubits
      - alpha1: Scaling factor for Round 1 encoding (default π/4)
      - alpha2: Scaling factor for Round 2 encoding (default π/2)
      - n_segments: Number of segments for robust clustering (default 4)
      - correlation_threshold: Threshold for filtering weak correlations (default 0.0)
      - covariance_matrix: Optional 80x80 covariance matrix computed from training data
      - cluster_method: Clustering method to use ('spectral' or 'agglomerative', default 'spectral')
      - use_dd: Flag to include an optional dynamical decoupling layer (default False)
    """

    def __init__(self, n_qubits: int, alpha1: float = np.pi/4, alpha2: float = np.pi/2, n_segments: int = 4,
                 correlation_threshold: float = 0.0, covariance_matrix: Optional[np.ndarray] = None,
                 cluster_method: str = 'spectral', use_dd: bool = False) -> None:
        """Initialize the Multi-Scale Reuploading with Alternating Ring-Star Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits available for the circuit.
            alpha1 (float, optional): Scaling factor for Round 1 encoding. Default is π/4.
            alpha2 (float, optional): Scaling factor for Round 2 encoding. Default is π/2.
            n_segments (int, optional): Number of segments for robust clustering. Default is 4.
            correlation_threshold (float, optional): Threshold to filter weak correlations in the covariance matrix.
                Default is 0.0 (no thresholding).
            covariance_matrix (Optional[np.ndarray], optional): A precomputed 80x80 covariance matrix used to compute
                the feature reordering permutation. If None, natural ordering is used.
            cluster_method (str, optional): The clustering method to use ('spectral' or 'agglomerative'). Default is 'spectral'.
            use_dd (bool, optional): Flag to include the optional dynamical decoupling layer. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.n_segments: int = n_segments
        self.correlation_threshold: float = correlation_threshold
        self.use_dd: bool = use_dd
        self.cluster_method: str = cluster_method.lower()

        # Determine feature reordering permutation τ using robust covariance-based clustering if covariance_matrix is provided
        if covariance_matrix is not None:
            if covariance_matrix.shape != (self.total_features, self.total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            # Apply thresholding on covariance values if needed
            cov_matrix = np.copy(covariance_matrix)
            if self.correlation_threshold > 0.0:
                cov_matrix = np.where(np.abs(cov_matrix) >= self.correlation_threshold, cov_matrix, 0.0)

            # Use clustering to segment features into groups
            if self.cluster_method == 'spectral':
                # Spectral clustering requires a similarity matrix; use absolute covariance values
                similarity = np.abs(cov_matrix)
                clustering = SpectralClustering(n_clusters=self.n_segments, affinity='precomputed', assign_labels='kmeans', random_state=42)
                labels = clustering.fit_predict(similarity)
            else:
                # Default to Agglomerative Clustering with Ward linkage
                clustering = AgglomerativeClustering(n_clusters=self.n_segments, linkage='ward')
                labels = clustering.fit_predict(cov_matrix)

            # Group feature indices by their cluster labels
            segments: dict = {}
            for idx, label in enumerate(labels):
                segments.setdefault(label, []).append(idx)

            # Within each segment, reorder features by descending total absolute correlation within the segment
            self.permutation: List[int] = []
            for label in sorted(segments.keys()):
                seg_indices = segments[label]
                if len(seg_indices) > 1:
                    ordered_seg = sorted(seg_indices, key=lambda i: np.sum(np.abs(cov_matrix[i, seg_indices])), reverse=True)
                else:
                    ordered_seg = seg_indices
                self.permutation.extend(ordered_seg)
        else:
            # If no covariance matrix is provided, use natural ordering
            self.permutation = list(range(self.total_features))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Scale Reuploading with Alternating Ring-Star Entanglement Feature Map.

        The circuit is composed of two rounds:
          1. Round 1:
             - Encode features using rotation gates R_{a(i)} with angle (π/4)*x_{τ(i)}.
             - The rotation axis is chosen cyclically: Rz if i mod 3 == 0, Rx if i mod 3 == 1, Ry if i mod 3 == 2.
             - Features are assigned to qubits in contiguous blocks, as determined by the reordering permutation.
             - Apply a ring entanglement layer: a closed loop of CNOT gates connecting adjacent qubits.
          2. (Optional) Dynamical decoupling layer U_dd to mitigate decoherence.
          3. Round 2:
             - Reupload encoded features using rotation gates with angle (π/2)*x_{τ(i)}.
             - Apply a star entanglement layer where a central qubit (qubit 1) is entangled with all other qubits.

        Overall, the circuit is:
          U(x) = U_star · U_enc^(2)(x) · [U_dd] · U_ring · U_enc^(1)(x)

        Args:
            x (np.ndarray): Input data array of shape (80,), with values normalized to [0, 1].
        """
        # Round 1 Encoding with scaling factor alpha1
        self._apply_encoding(x, scaling=self.alpha1)
        
        # Apply Ring Entanglement Layer
        self._apply_ring_entanglement()
        
        # Optional Dynamical Decoupling Layer
        if self.use_dd:
            self._apply_dynamical_decoupling()
        
        # Round 2 Encoding with scaling factor alpha2
        self._apply_encoding(x, scaling=self.alpha2)
        
        # Apply Star Entanglement Layer
        self._apply_star_entanglement()

    def _apply_encoding(self, x: np.ndarray, scaling: float) -> None:
        """Encode the input features onto qubits using rotation gates with a specified scaling factor.

        For each feature in the reordered order (τ), compute the rotation angle = scaling * x[τ(i)], and
        assign it to a qubit using contiguous block assignment. The rotation gate is chosen cyclically
        among Rz, Rx, and Ry.

        Args:
            x (np.ndarray): Input data array of shape (80,).
            scaling (float): Scaling factor for the rotation angle.
        """
        # Determine block size for contiguous assignment (assuming total_features is divisible by n_qubits)
        block_size: int = self.total_features // self.n_qubits
        for i in range(self.total_features):
            feature_idx: int = self.permutation[i]
            angle: float = scaling * float(x[feature_idx])
            # Assign qubit based on contiguous block: first block_size features to qubit 0, next block_size to qubit 1, etc.
            qubit: int = i // block_size
            # Choose rotation gate in cyclic order: Rz if i mod 3 == 0, Rx if i mod 3 == 1, Ry if i mod 3 == 2
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

    def _apply_ring_entanglement(self) -> None:
        """Apply the ring entanglement layer using a closed loop of CNOT gates connecting adjacent qubits."""
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_dynamical_decoupling(self) -> None:
        """Apply an optional dynamical decoupling layer to mitigate decoherence.

        A simple decoupling sequence is implemented by applying two successive Pauli X gates on each qubit,
        which together form an identity operation.
        """
        for q in range(self.n_qubits):
            qml.PauliX(wires=[q])
            qml.PauliX(wires=[q])

    def _apply_star_entanglement(self) -> None:
        """Apply the star entanglement layer where a central qubit is entangled with all other qubits using CNOT gates.

        The central qubit is chosen as qubit 1 if available; otherwise, qubit 0 is used.
        """
        central: int = 1 if self.n_qubits > 1 else 0
        for q in range(self.n_qubits):
            if q != central:
                qml.CNOT(wires=[central, q])
