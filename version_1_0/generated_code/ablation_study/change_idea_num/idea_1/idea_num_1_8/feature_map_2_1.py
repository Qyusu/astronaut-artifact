import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class DualRotationWithCrossEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Rotation with Cross-Entanglement Feature Map.

    This feature map encodes an 80-dimensional feature vector (obtained via PCA) into a quantum circuit designed
    for a 10-qubit system, but the design does not depend on the number of qubits. The feature vector is split
    into eight sequential blocks, each mapped to a sub-register of n_qubits. For each qubit in a given layer, two 
    rotation gates are applied (an RY gate followed by an RX gate) with rotation angles computed as 2π times the
    corresponding feature value. Optionally, an initial linear normalization can be applied to the features to ensure
    well-scaled rotations. After the rotations, two entanglement layers are applied: 
      (1) A ring entanglement connecting neighboring qubits via controlled-Z (CZ) gates.
      (2) A cross (diametrical) entanglement connecting qubit i with qubit i + n_qubits/2 (for even n_qubits).
    
    The cumulative effect is a complex feature map that produces the quantum state |Φ(x)⟩ whose inner product
    with that of another sample yields the kernel K(x, x') = |⟨Φ(x)|Φ(x')⟩|² used in QSVM classification.

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10. Must be even for diametrical entanglement.
        n_layers (int): Number of layers to apply. Each layer encodes n_qubits features. Default is 8.
        normalize (bool): Optional flag to apply a pre-encoding linear normalization on the input features. 
                          If True, features are scaled to the [0, 1] range. Default is False.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, normalize: bool = False) -> None:
        """Initialize the Dual-Rotation with Cross-Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10. Must be even.
            n_layers (int): Number of layers in the feature map circuit. Default is 8.
            normalize (bool): Flag to determine whether to apply pre-encoding normalization on the features.
        """
        # Ensure that the number of qubits is even for diametrical (cross) entanglement
        if n_qubits % 2 != 0:
            raise ValueError("n_qubits must be even for diametrical cross-entanglement.")

        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.normalize: bool = normalize

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit representing the dual-rotation with cross-entanglement feature map.
        
        The circuit is composed of n_layers layers. In each layer:
            1. For each qubit, apply an RY rotation followed by an RX rotation with angles computed as 2π * x_feature.
            2. Apply a ring entanglement using CZ gates between each qubit and its immediate neighbor.
            3. Apply a cross entanglement by connecting each qubit i with qubit (i + n_qubits/2).
        
        Optionally, a pre-encoding linear normalization step scales the input features to the [0, 1] range before
        encoding.
        
        Args:
            x (np.ndarray): Input data sample of shape (n_layers * n_qubits,), i.e., (80,) by default.
        """
        expected_length = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")

        # Optional pre-encoding normalization: scale features to [0, 1]
        if self.normalize:
            ptp = np.ptp(x)
            if ptp > 0:
                x = (x - np.min(x)) / ptp

        # Iterate over each layer
        for layer in range(self.n_layers):
            # Dual rotation encoding for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = 2 * np.pi * x[feature_index]
                # Apply RY rotation followed by RX rotation on the qubit
                qml.RY(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])

            # Apply ring entanglement: connect each qubit with its neighbor in a circular topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Apply cross (diametrical) entanglement: connect qubit i with qubit i + n_qubits/2
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])
