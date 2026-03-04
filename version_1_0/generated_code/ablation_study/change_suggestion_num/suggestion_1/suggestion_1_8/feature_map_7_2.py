import numpy as np
import pennylane as qml
from typing import Optional, List
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from sklearn.cluster import AgglomerativeClustering


class SeedFeatureMap(BaseFeatureMap):
    """
    Conditional Hierarchical Covariance Feature Map
    
    In this feature map, the 80-dimensional input is first adaptively segmented using a covariance matrix
    to group strongly correlated features. Within each segment, a covariance-based reordering arranges features
    so that those with high mutual correlations are adjacent. Each reordered feature is encoded onto a qubit
    using a fixed rotation gate with an angle equal to π multiplied by the feature value. The rotation axis
    cycles sequentially through Rz, Rx, and Ry, and qubit assignment is performed in a cyclic manner.
    A global ring entanglement layer (implemented via a chain of CNOT gates) is applied after encoding.
    For segments whose average normalized covariance exceeds a predetermined threshold T, a second hierarchical
    layer is applied. In this layer the segment is resegmented (using the same covariance data), re-encoded using
    identical rotation rules, and followed by an additional entanglement layer. The overall circuit is given by
    U(x) = U^(2)(x) U^(1)(x), with U^(2)(x) applied conditionally.
    
    Note: This implementation is independent of the number of qubits, though it will be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_segments: int = 4, threshold: float = 0.5, n_subsegments: int = 2, covariance_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Conditional Hierarchical Covariance Feature Map.
        
        Args:
            n_qubits (int): Number of qubits (e.g., 10 for a 10-qubit simulator).
            n_segments (int, optional): Number of segments for layer 1 segmentation. Default is 4.
            threshold (float, optional): Threshold for average normalized covariance to trigger a second encoding layer. Default is 0.5.
            n_subsegments (int, optional): Number of subsegments for layer 2 segmentation. Default is 2.
            covariance_matrix (Optional[np.ndarray], optional): A robustly computed 80x80 covariance matrix for the features.
                If provided, it is used for adaptive segmentation and reordering.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_segments: int = n_segments
        self.threshold: float = threshold
        self.n_subsegments: int = n_subsegments
        self.total_features: int = 80

        if covariance_matrix is not None:
            if covariance_matrix.shape != (self.total_features, self.total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")

            # Layer 1 segmentation using Agglomerative Clustering
            clustering = AgglomerativeClustering(n_clusters=self.n_segments, linkage='ward')
            labels = clustering.fit_predict(covariance_matrix)
            segments_dict = {}
            for idx, label in enumerate(labels):
                segments_dict.setdefault(label, []).append(idx)

            # Order segments by label and reorder features within each segment based on covariance sums
            self.segments: List[List[int]] = []
            for label in sorted(segments_dict.keys()):
                seg = segments_dict[label]
                if len(seg) > 1:
                    ordered_seg = sorted(seg, key=lambda i: np.sum(np.abs(covariance_matrix[i, seg])), reverse=True)
                else:
                    ordered_seg = seg
                self.segments.append(ordered_seg)

            # Global ordering for layer 1: concatenate the ordered segments
            self.global_order_layer1: List[int] = []
            for seg in self.segments:
                self.global_order_layer1.extend(seg)

            # Compute the normalized covariance matrix using global min and max (excluding diagonal)
            cov_abs = np.abs(covariance_matrix)
            mask = np.ones(cov_abs.shape, dtype=bool)
            np.fill_diagonal(mask, False)
            global_min = np.min(cov_abs[mask])
            global_max = np.max(cov_abs[mask])
            normalized_cov = (cov_abs - global_min) / (global_max - global_min)

            # Determine qualifying segments for the second layer based on average normalized covariance
            self.second_layer_orders: List[List[int]] = []
            for seg in self.segments:
                if len(seg) > 1:
                    seg_matrix = normalized_cov[np.ix_(seg, seg)]
                    num_elements = len(seg) * (len(seg) - 1)
                    avg_cov = (np.sum(seg_matrix) - np.trace(seg_matrix)) / num_elements if num_elements > 0 else 0.0
                else:
                    avg_cov = 0.0

                # If the segment's average normalized covariance exceeds the threshold, apply a second hierarchical layer
                if avg_cov >= self.threshold and len(seg) > 1:
                    if len(seg) > 2:
                        # Resegment the segment into subsegments using Agglomerative Clustering
                        embedding = normalized_cov[np.ix_(seg, seg)]
                        sub_clustering = AgglomerativeClustering(n_clusters=self.n_subsegments, linkage='ward')
                        sub_labels = sub_clustering.fit_predict(embedding)
                        subsegments_dict = {}
                        for idx, sub_label in enumerate(sub_labels):
                            subsegments_dict.setdefault(sub_label, []).append(seg[idx])
                        second_order: List[int] = []
                        for sub_label in sorted(subsegments_dict.keys()):
                            subseg = subsegments_dict[sub_label]
                            if len(subseg) > 1:
                                ordered_subseg = sorted(subseg, key=lambda i: np.sum(normalized_cov[i, subseg]), reverse=True)
                            else:
                                ordered_subseg = subseg
                            second_order.extend(ordered_subseg)
                        self.second_layer_orders.append(second_order)
                    else:
                        # For segments of size 2, use the same ordering as in layer 1
                        self.second_layer_orders.append(seg)
        else:
            # If no covariance matrix is provided, partition features evenly with natural ordering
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
            self.global_order_layer1 = base_order
            self.second_layer_orders = []

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Conditional Hierarchical Covariance Feature Map.
        
        The circuit is constructed as follows:
          1. Layer 1 Encoding: The 80 features are reordered according to the precomputed global ordering and
             encoded onto qubits using fixed rotations Rz, Rx, and Ry (angle = π*x_feature) with cyclic qubit assignment.
          2. Layer 1 Entanglement: A global ring entanglement is applied via CNOT gates connecting neighboring qubits.
          3. Conditional Layer 2 Encoding: For segments with average normalized covariance above the threshold,
             a second hierarchical encoding (resegmentation and reordering) is applied using the same rotation rules.
          4. Layer 2 Entanglement: An additional ring of CNOT gates is applied if layer 2 encoding is performed.
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Layer 1 Encoding
        for i, feature_idx in enumerate(self.global_order_layer1):
            angle: float = np.pi * float(x[feature_idx])
            qubit: int = i % self.n_qubits
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

        # Layer 1 Global Entanglement: Create a ring of CNOT gates
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Conditional Layer 2 Encoding (applied if any segment qualifies)
        counter: int = 0
        for order in self.second_layer_orders:
            for feature_idx in order:
                angle: float = np.pi * float(x[feature_idx])
                qubit: int = counter % self.n_qubits
                if counter % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif counter % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                counter += 1

        # If any Layer 2 encoding was applied, add an additional entanglement layer
        if counter > 0:
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

        return
