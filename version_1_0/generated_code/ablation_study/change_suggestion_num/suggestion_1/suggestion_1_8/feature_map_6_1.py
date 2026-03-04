import numpy as np
import pennylane as qml
from typing import List, Optional
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Optional clustering import
from sklearn.cluster import AgglomerativeClustering


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Segmented Covariance-Sorted Global Ring Feature Map.

    This quantum feature map first partitions the 80 PCA-reduced features into adaptive segments based on
    their covariance relationships (optionally via unsupervised clustering). Within each segment, the features
    are reordered (either via clustering or by using an equal split when no covariance matrix is provided)
    and then normalized using z-score normalization (i.e. centering by the segment mean and scaling by the segment's
    standard deviation). Each feature in the globally concatenated ordering is then encoded on a qubit using a
    fixed rotation gate with an angle defined by

        θ = π · s(segment) · ((x - μ) / s(segment)) = π · (x - μ)

    where μ is the segment mean and s(segment) is the segment standard deviation (with a fallback value
    of 1 if the standard deviation is zero). The rotation axis cycles deterministically among Rz, Rx, and Ry
    (with the rule: if the global ordering index modulo 3 equals 0, 1, or 2 then apply Rz, Rx, or Ry,
    respectively), and the feature is assigned to a qubit according to (global_index mod Q) where Q is the total
    number of qubits. After encoding all features, a global entanglement layer is applied using a closed ring
    of CNOT gates connecting each qubit to its neighbor.

    Note: Although the feature map design is independent of the number of qubits, the circuit will be executed on a
    10-qubit simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        n_segments: int = 4,
        covariance_matrix: Optional[np.ndarray] = None
    ) -> None:
        """Initialize the Adaptive Segmented Covariance-Sorted Global Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for a 10-qubit simulator).
            n_segments (int, optional): Number of segments to partition the 80 features into. When a covariance
                matrix is provided, this determines the number of clusters. Default is 4.
            covariance_matrix (Optional[np.ndarray], optional): An 80x80 covariance matrix. If provided, the
                features are clustered based on their covariance profiles to form adaptive segments. If not
                provided, an equal partition of the 80 features is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_segments: int = n_segments

        total_features: int = 80
        # If a covariance matrix is provided, use clustering to determine adaptive segments
        if covariance_matrix is not None:
            if covariance_matrix.shape != (total_features, total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            # Each feature is represented by its covariance vector (its row in the covariance matrix)
            feature_vectors = covariance_matrix
            clustering = AgglomerativeClustering(n_clusters=self.n_segments)
            labels = clustering.fit_predict(feature_vectors)
            # Group feature indices by their cluster label
            segments_dict = {}
            for idx, label in enumerate(labels):
                segments_dict.setdefault(label, []).append(idx)
            # For each segment, optionally sort the features within the cluster (here we sort by index for determinism)
            self.segments: List[List[int]] = []
            for label in sorted(segments_dict.keys()):
                sorted_segment = sorted(segments_dict[label])
                self.segments.append(sorted_segment)
        else:
            # If no covariance matrix provided, use the identity ordering and partition equally
            permutation = list(range(total_features))
            self.segments = []
            segment_size: int = total_features // self.n_segments
            remainder: int = total_features % self.n_segments
            start: int = 0
            for i in range(self.n_segments):
                extra: int = 1 if i < remainder else 0
                end: int = start + segment_size + extra
                self.segments.append(permutation[start:end])
                start = end

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Segmented Covariance-Sorted Global Ring Feature Map.

        The procedure is as follows:
          1. The 80 input features (assumed to be PCA components) are partitioned into adaptive segments based on
             covariance (or equally if no covariance matrix is provided).
          2. Within each segment, z-score normalization is performed using the segment's mean and standard deviation.
          3. Features are then encoded using a rotation gate with an angle defined as:
                 θ = π · s · ((x - μ) / s) = π · (x - μ)
             where μ is the segment mean and s is the segment standard deviation (with a fallback to 1 if s = 0).
             The rotation axis is chosen cyclically among Rz, Rx, and Ry based on the global feature ordering index modulo 3.
          4. Each feature is assigned to a qubit via (global_index mod n_qubits) (with n_qubits = 10 in this execution).
          5. After encoding all features, a global entanglement layer is applied using a ring of CNOT gates
             connecting qubit q to qubit (q+1) mod n_qubits.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        global_index: int = 0  # To track the ordering across segments

        # Iterate over each segment (each segment is a list of feature indices)
        for segment in self.segments:
            # Extract the feature values for this segment
            seg_values = np.array([x[idx] for idx in segment])
            # Perform z-score normalization for the segment
            seg_mean = np.mean(seg_values)
            seg_std = np.std(seg_values)
            if seg_std == 0:
                seg_std = 1.0  # Avoid division by zero if standard deviation is zero

            # Encode each feature in the segment
            for feature_idx in segment:
                # Compute the normalized value for the feature in its segment
                normalized_val = (x[feature_idx] - seg_mean) / seg_std
                # Compute the rotation angle: π · s * normalized_val, where s is the segment's std
                angle = np.pi * seg_std * normalized_val  # This simplifies to π*(x - seg_mean)

                # Determine qubit assignment using global ordering (cyclic assignment)
                qubit: int = global_index % self.n_qubits

                # Select the rotation gate based on the global index modulo 3
                mod_val = global_index % 3
                if mod_val == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif mod_val == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif mod_val == 2:
                    qml.RY(phi=angle, wires=[qubit])

                global_index += 1

        # Global entanglement layer: apply a ring of CNOT gates connecting each qubit to its neighbor
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        return
