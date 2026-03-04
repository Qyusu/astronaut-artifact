import numpy as np
import pennylane as qml
from typing import List, Optional
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Import clustering tool for adaptive segmentation
from sklearn.cluster import AgglomerativeClustering


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Adaptive Covariance-Reordered Multi-layer Feature Map.

    This feature map implements a two-layer encoding strategy. In Layer 1, the 80-dimensional PCA-reduced input
    is segmented adaptively based on covariance analysis. Within each segment, features are reordered so that
    highly correlated features are adjacent. Each feature is encoded on a qubit with a rotation gate whose angle
    is π * x, with the rotation axis cyclically chosen among Rz, Rx, and Ry. A global entanglement layer is
    then applied in a ring topology via CNOT gates.

    Layer 2 repeats a complementary segmentation and reordering (using a different clustering linkage or reversing
    the order) to refine the encoding, and it is similarly followed by a ring entanglement layer. The full circuit
    is U(x) = U^(2)(x) U^(1)(x) where each U^(i)(x) consists of an encoding followed by global entanglement.

    Although the design is independent of the number of qubits, it is executed here on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_segments: int = 4, covariance_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Hierarchical Adaptive Covariance-Reordered Multi-layer Feature Map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_segments (int, optional): Number of segments to partition the 80 features into. Default is 4.
            covariance_matrix (Optional[np.ndarray], optional): An 80x80 covariance matrix used for adaptive segmentation.
                If provided, clustering based on covariance is applied. If not, an equal partition is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_segments: int = n_segments
        total_features: int = 80

        # Prepare segmentation for Layer 1 and Layer 2
        # If a covariance matrix is provided, use clustering for adaptive segmentation
        if covariance_matrix is not None:
            if covariance_matrix.shape != (total_features, total_features):
                raise ValueError("covariance_matrix must be of shape (80, 80).")

            # Layer 1 segmentation: use 'ward' linkage for clustering
            clustering1 = AgglomerativeClustering(n_clusters=self.n_segments, linkage='ward')
            labels1 = clustering1.fit_predict(covariance_matrix)
            segments1 = {}
            for idx, label in enumerate(labels1):
                segments1.setdefault(label, []).append(idx)
            # For determinism, sort features within each segment in ascending order
            self.segments_layer1: List[List[int]] = []
            for label in sorted(segments1.keys()):
                self.segments_layer1.append(sorted(segments1[label]))

            # Layer 2 segmentation: use a complementary approach via 'complete' linkage
            clustering2 = AgglomerativeClustering(n_clusters=self.n_segments, linkage='complete')
            labels2 = clustering2.fit_predict(covariance_matrix)
            segments2 = {}
            for idx, label in enumerate(labels2):
                segments2.setdefault(label, []).append(idx)
            # For complementary reordering, sort each segment in descending order
            self.segments_layer2: List[List[int]] = []
            for label in sorted(segments2.keys()):
                self.segments_layer2.append(sorted(segments2[label], reverse=True))
        else:
            # No covariance matrix provided: use equal partitioning
            base_order = list(range(total_features))
            self.segments_layer1 = []
            self.segments_layer2 = []
            segment_size: int = total_features // self.n_segments
            remainder: int = total_features % self.n_segments
            start: int = 0
            for i in range(self.n_segments):
                extra: int = 1 if i < remainder else 0
                end: int = start + segment_size + extra
                segment = base_order[start:end]
                self.segments_layer1.append(segment.copy())
                # For layer 2, use the reversed order in each segment
                self.segments_layer2.append(segment[::-1])
                start = end

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Adaptive Covariance-Reordered Multi-layer Feature Map.

        The circuit consists of two layers:
          - Layer 1: Adaptive segmentation/reordering followed by encoding via rotation gates Rz, Rx, Ry (angle = π*x)
            and a global ring entanglement layer with CNOTs.
          - Layer 2: A complementary segmentation and reordering is applied, followed by a similar encoding and
            global entanglement layer. The full circuit is U(x) = U^(2)(x) U^(1)(x).

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Layer 1 Encoding
        global_index_layer1: int = 0  # Tracks global ordering for layer 1
        for segment in self.segments_layer1:
            for feature_idx in segment:
                # Compute rotation angle: π * x_value
                angle: float = np.pi * float(x[feature_idx])
                # Assign feature to qubit (cyclic mapping)
                qubit: int = global_index_layer1 % self.n_qubits
                # Choose rotation gate based on global index modulo 3
                if global_index_layer1 % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif global_index_layer1 % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:  # global_index_layer1 % 3 == 2
                    qml.RY(phi=angle, wires=[qubit])
                global_index_layer1 += 1

        # Global entanglement for Layer 1 using a ring of CNOT gates
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Layer 2 Encoding
        global_index_layer2: int = 0  # Tracks global ordering for layer 2
        for segment in self.segments_layer2:
            for feature_idx in segment:
                angle: float = np.pi * float(x[feature_idx])
                qubit: int = global_index_layer2 % self.n_qubits
                if global_index_layer2 % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif global_index_layer2 % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:  # global_index_layer2 % 3 == 2
                    qml.RY(phi=angle, wires=[qubit])
                global_index_layer2 += 1

        # Global entanglement for Layer 2 using a ring of CNOT gates
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        return
