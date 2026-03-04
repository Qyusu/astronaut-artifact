import numpy as np
import pennylane as qml
from typing import List, Optional
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Adaptive Correlated Global Entangled Feature Map.

    This feature map implements a hierarchical two-layer encoding of 80 input features. In the first layer, the features
    are dynamically grouped into segments (S₁^(1), S₂^(1), …, Sₘ₁^(1)) using adaptive segmentation (e.g., based on a precomputed
    covariance matrix). For each segment, every feature i is encoded on a qubit (assigned using i mod n_qubits) by applying a
    rotation gate with angle θᵢ = π·x[i]. The rotation axis is selected cyclically based on i mod 3 as follows:
        • if i mod 3 == 0: RZ
        • if i mod 3 == 1: RX
        • if i mod 3 == 2: RY
    After encoding the features of a segment, a global ring entanglement layer is applied by performing CNOT gates in a closed loop
    across all qubits.

    The second layer repeats a similar process with a different adaptive segmentation (S₁^(2), S₂^(2), …, Sₘ₂^(2)) of the same
    80 features, further enriching the quantum state by capturing multi-scale feature correlations. The overall circuit is
    given by U(x) = U^(2)(x) U^(1)(x), where U^(1)(x) and U^(2)(x) are constructed as products over their respective segments.

    Note:
      - By default, if no custom segmentation is provided, uniform segmentation of the 80 features is used for each layer.
      - This implementation is designed under the assumption that the feature map does not depend on the number of qubits;
        however, it will be executed on a 10-qubit simulator (i.e., n_qubits=10).
    """

    def __init__(
        self,
        n_qubits: int,
        m1: int = 4,
        m2: int = 4,
        custom_segments_layer1: Optional[List[List[int]]] = None,
        custom_segments_layer2: Optional[List[List[int]]] = None
    ) -> None:
        """Initialize the Hierarchical Adaptive Correlated Global Entangled Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (e.g., 10 for a 10-qubit simulator).
            m1 (int, optional): Number of segments for the first layer. Default is 4.
            m2 (int, optional): Number of segments for the second layer. Default is 4.
            custom_segments_layer1 (Optional[List[List[int]]], optional): Custom segmentation for the first layer.
                If provided, it must partition the 80 features (indices 0 to 79) uniquely. Default is None.
            custom_segments_layer2 (Optional[List[List[int]]], optional): Custom segmentation for the second layer.
                If provided, it must partition the 80 features uniquely. Default is None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Setup segmentation for the first layer
        if custom_segments_layer1 is None:
            if 80 % m1 != 0:
                raise ValueError(f"Number of segments m1 = {m1} does not evenly divide 80 features.")
            seg_size1: int = 80 // m1
            self.first_layer_segments: List[List[int]] = [
                list(range(seg * seg_size1, (seg + 1) * seg_size1)) for seg in range(m1)
            ]
        else:
            all_indices1 = [idx for segment in custom_segments_layer1 for idx in segment]
            if sorted(all_indices1) != list(range(80)):
                raise ValueError("custom_segments_layer1 must partition the 80 features completely and uniquely.")
            self.first_layer_segments = custom_segments_layer1

        # Setup segmentation for the second layer
        if custom_segments_layer2 is None:
            if 80 % m2 != 0:
                raise ValueError(f"Number of segments m2 = {m2} does not evenly divide 80 features.")
            seg_size2: int = 80 // m2
            self.second_layer_segments: List[List[int]] = [
                list(range(seg * seg_size2, (seg + 1) * seg_size2)) for seg in range(m2)
            ]
        else:
            all_indices2 = [idx for segment in custom_segments_layer2 for idx in segment]
            if sorted(all_indices2) != list(range(80)):
                raise ValueError("custom_segments_layer2 must partition the 80 features completely and uniquely.")
            self.second_layer_segments = custom_segments_layer2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the hierarchical feature map.
        
        The circuit applies two sequential layers. In each layer, the 80 input features are partitioned into segments. For each
        segment, every feature i is encoded using a rotation gate R_{a(i)} with angle π·x[i] on qubit (i mod n_qubits), where
        the rotation axis a(i) is chosen as follows:
            - if i mod 3 == 0: apply RZ
            - if i mod 3 == 1: apply RX
            - if i mod 3 == 2: apply RY
        After processing all features in a segment, a global ring of CNOT gates is applied to entangle all qubits in that layer.

        The full circuit is given by U(x) = U^(2)(x) U^(1)(x), where U^(1)(x) and U^(2)(x) correspond to the first and second
        layers, respectively.

        Args:
            x (np.ndarray): Input data array of shape (80,), with each element normalized to the range [0.0, 1.0].
        """
        # First Layer: Process each segment in the first adaptive segmentation
        for segment in self.first_layer_segments:
            # Apply rotation gates for features in the current segment
            for i in segment:
                angle: float = np.pi * x[i]
                qubit: int = i % self.n_qubits
                if i % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif i % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif i % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Global ring entanglement for the first layer using CNOT gates
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

        # Second Layer: Process each segment in the second adaptive segmentation
        for segment in self.second_layer_segments:
            # Apply rotation gates for features in the current segment
            for i in segment:
                angle: float = np.pi * x[i]
                qubit: int = i % self.n_qubits
                if i % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif i % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif i % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Global ring entanglement for the second layer using CNOT gates
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

        # End of feature map construction
        return
