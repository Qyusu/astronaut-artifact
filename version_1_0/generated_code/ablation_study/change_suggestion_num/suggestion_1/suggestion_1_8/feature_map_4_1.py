import numpy as np
import pennylane as qml
from typing import List, Optional
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Correlation-based Multi-layer Feature Map.

    This feature map implements an adaptive segmentation of the 80 input features into multiple segments based on precomputed
    correlation (covariance) information. In practice, robust covariance estimation (e.g., Ledoit-Wolf shrinkage) can be used to
    determine feature groups that are highly correlated. For each segment, the features are encoded by applying single-qubit
    rotation gates with angles computed as π·x_i, where x_i is the i-th input feature. The assignment to qubits is done
    via a modulo-based strategy (q = i mod Q, with Q being the number of qubits), and the rotation axis is chosen cyclically
    among Rz, Rx, and Ry based on (i+1) mod 3 (i.e., if (i+1) mod 3 == 0 use Rz, == 1 use Rx, and == 2 use Ry).
    After the rotation layer for a segment, a global entanglement layer is applied using a closed ring of CNOT gates to
    entangle all qubits, thereby capturing both local segment correlations and higher-order inter-segment interactions.

    Note: In a real-world application, the segmentation could be further refined using hardware calibration data and dynamic
    thresholding based on the covariance eigenvalue distribution. Here, an optional parameter 'custom_segments' allows for
    the adaptive grouping of feature indices. If 'custom_segments' is not provided, a uniform segmentation (equal contiguous
    blocks) is used by default.
    """

    def __init__(self, n_qubits: int, n_segments: int = 4, custom_segments: Optional[List[List[int]]] = None) -> None:
        """Initialize the Adaptive Correlation-based Multi-layer Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (e.g., 10 for a 10-qubit simulator).
            n_segments (int, optional): Number of segments to partition the 80 input features if no custom segmentation is provided.
                                        Default is 4.
            custom_segments (Optional[List[List[int]]], optional): A user-defined partition of feature indices. Each inner list
                                        contains indices (0-indexed) that form a segment. If provided, the union of all segments
                                        must be exactly the set of indices from 0 to 79. Default is None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_segments: int = n_segments
        self.custom_segments: Optional[List[List[int]]] = custom_segments

        if self.custom_segments is None:
            # Use uniform segmentation: features are divided into equal contiguous blocks
            if 80 % self.n_segments != 0:
                raise ValueError(f"Number of segments {self.n_segments} does not evenly divide 80 features.")
            seg_size: int = 80 // self.n_segments
            self.segments: List[List[int]] = [list(range(seg * seg_size, (seg + 1) * seg_size)) for seg in range(self.n_segments)]
        else:
            # Validate that the provided custom segments partition the 80 features uniquely
            all_indices = [index for segment in self.custom_segments for index in segment]
            if sorted(all_indices) != list(range(80)):
                raise ValueError("custom_segments must partition the 80 features completely and uniquely.")
            self.segments = self.custom_segments

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Correlation-based Multi-layer Feature Map.

        The circuit is constructed by iterating over each segment of features. For each feature index i in a segment:
          - The rotation angle is computed as angle = π * x[i] (with x[i] normalized in [0, 1]).
          - A qubit is selected using a modulo assignment: qubit = i mod n_qubits.
          - The rotation gate is chosen cyclically based on (i+1) mod 3:
                * (i+1) mod 3 == 0: apply RZ
                * (i+1) mod 3 == 1: apply RX
                * (i+1) mod 3 == 2: apply RY
          After encoding all features in the segment, a global entanglement layer is applied by
          connecting the qubits in a closed ring using CNOT gates.

        Args:
            x (np.ndarray): Input data of shape (80,), with each feature normalized to the range [0.0, 1.0].
        """
        # Process each segment (adaptive or uniform based on initialization)
        for segment in self.segments:
            # Encode the features for the current segment
            for i in segment:
                angle: float = np.pi * x[i]
                # Determine the rotation axis based on (i+1) mod 3 for cyclic selection
                axis_selector: int = (i + 1) % 3
                # Assign feature i to a qubit based on modulo assignment
                qubit: int = i % self.n_qubits
                
                if axis_selector == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif axis_selector == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif axis_selector == 2:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply a global entanglement layer (closed ring of CNOT gates) after each segment
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
        
        # End of feature map construction
        return
