import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridStride9WithEnhancedQubitConditionedRotationAndOptimizedDualEntanglementPathwaysFeatureMap(BaseFeatureMap):
    """
    Hybrid Stride-9 with Enhanced Qubit-Conditioned Rotation and Optimized Dual Entanglement Pathways Feature Map.

    This feature map uses an 80-dimensional normalized input vector to encode information into a quantum state on n_qubits over 8 layers.
    For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ n_qubits), a feature index is computed as:
        k(l,i) = (((l-1) * 9 + (i-1)) mod 80) + 1
    We implement this in code using 0-indexing as:
        feature_index = ((layer * stride) + qubit) mod 80
    where 'layer' and 'qubit' are 0-indexed, and stride is set to 9.

    The rotation order is determined based on the product of the 1-indexed layer and qubit numbers. Specifically,
    if ((layer+1) * (qubit+1)) mod 2 equals 0 then the rotation order is:
        R_y(pi * x[feature_index]) followed by R_z((pi/2) * x[feature_index])
    Otherwise, the order is reversed.

    The entanglement block in each layer consists of three stages:
      1. Star Entanglement: Connect qubit 1 (index 0) to all other qubits via CZ gates.
      2. Ring Entanglement: Connect each qubit i with qubit ((i+1) mod n_qubits) via CZ gates.
      3. Sparse Long-Range Entanglement: Apply CZ gates between qubit pairs (2,7), (3,8), and (4,9) in 1-indexed notation,
         which correspond to wires [1,6], [2,7], and [3,8] in 0-indexed notation.

    The overall circuit is constructed as a product over layers, applying the rotations on each qubit followed by the entanglement block.
    This design is hardware-aware and aims to lower circuit depth via parallelizable entanglement operations.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 9) -> None:
        """Initialize the feature map with the number of qubits, layers, and stride parameters.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the current design).
            layers (int, optional): Number of sequential layers in the circuit. Defaults to 8.
            stride (int, optional): Stride used for cyclic overlapping feature encoding. Defaults to 9.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The input vector x is expected to be an 80-dimensional NumPy array with values in [0, 1].
        For each layer (l = 1,...,8) and each qubit (i = 1,...,n_qubits):
          - Compute the feature index using the formula:
                feature_index = ((layer * stride) + qubit) mod 80
          - Determine the rotation order based on the product of (l) and (i) in 1-indexed form:
                If ((l)*(i)) mod 2 == 0 then apply R_y(pi * x[feature_index]) followed by R_z((pi/2) * x[feature_index]).
                Otherwise, apply R_z((pi/2) * x[feature_index]) followed by R_y(pi * x[feature_index]).
          - After the rotations for all qubits in a layer, execute the entanglement block which comprises:
                1. Star Entanglement: CZ between qubit 1 (wire 0) and every other qubit.
                2. Ring Entanglement: CZ between each qubit i and qubit ((i+1) mod n_qubits).
                3. Sparse Long-Range Entanglement: CZ on qubit pairs (1,6), (2,7), and (3,8) in 0-indexed notation.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}")

        # Loop over each layer
        for layer in range(self.layers):
            # Apply qubit-specific rotations
            for qubit in range(self.n_qubits):
                # Compute the feature index using stride 9 and modulo 80
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Determine the rotation order based on the product of 1-indexed layer and qubit values
                if ((layer + 1) * (qubit + 1)) % 2 == 0:
                    # If (l*i) mod 2 equals 0: R_y then R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # Otherwise: R_z then R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])

            # Entanglement Block
            # Stage 1: Star Entanglement - Connect qubit 1 (index 0) to qubits 2 through n_qubits
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])

            # Stage 2: Ring Entanglement - Connect each qubit i with qubit ((i+1) mod n_qubits)
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])

            # Stage 3: Sparse Long-Range Entanglement - Apply CZ on specific qubit pairs
            # The required pairs in 1-indexed notation are (2,7), (3,8), and (4,9), which correspond to (1,6), (2,7), and (3,8) in 0-indexed notation.
            if self.n_qubits >= 7:
                qml.CZ(wires=[1, 6])
            if self.n_qubits >= 8:
                qml.CZ(wires=[2, 7])
            if self.n_qubits >= 9:
                qml.CZ(wires=[3, 8])
