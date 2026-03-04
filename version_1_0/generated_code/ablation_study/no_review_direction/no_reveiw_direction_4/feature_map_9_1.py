import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternateStride6WithQubitSpecificRandomizedRotationAndLongRangeEntanglementFeatureMap(BaseFeatureMap):
    """
    Alternate Stride-6 with Qubit-specific Randomized Rotation and Long-range Entanglement Feature Map.

    This feature map embeds an 80-dimensional normalized input vector into a 10-qubit quantum state over 8 layers.
    For each layer l (1 ≤ l ≤ 8) and each qubit i (1 ≤ i ≤ 10), the feature index is computed as:
        k(l,i) = (((l-1)×6 + (i-1)) mod 80) + 1
    In the code (using 0-indexing), the feature index is computed as:
        feature_index = ((layer * stride) + qubit) mod 80
    where 'layer' and 'qubit' are 0-indexed.

    The rotation on each qubit is determined by the condition:
        if ((l + 2×i) mod 2) == 0 then
            apply R_y(π · x[k]) followed by R_z((π/2) · x[k])
        else
            apply R_z((π/2) · x[k]) followed by R_y(π · x[k])
    (Note: here l and i are interpreted in 1-indexed notation, so in code we use (layer+1) and (qubit+1)).

    The entanglement block in each layer consists of three stages:
      1. Star Entanglement: Apply CZ between qubit 1 and qubits 2 through 10.
      2. Ring Entanglement: Apply CZ between each qubit i and qubit ((i+1) mod 10).
      3. Long-range Entanglement: Apply CZ between each qubit i and qubit (((i+5) mod 10) + 1), which in 0-indexed notation is between qubit i and qubit ((i+6) mod 10).

    The circuit is constructed deterministically without trainable parameters, ensuring a linear encoding of the input features.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 6) -> None:
        """
        Initialize the feature map with the specified number of qubits, layers, and stride.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the current design).
            layers (int, optional): Number of layers in the circuit. Defaults to 8.
            stride (int, optional): Stride value for cyclic overlapping feature encoding. Defaults to 6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The input x is an 80-dimensional NumPy array with elements in the range [0, 1].
        For each layer (l = 1,...,8) and qubit (i = 1,...,10):
          - Compute the feature index:
                feature_index = ((layer * stride + qubit) mod 80)   (0-indexed)
          - Determine the rotation order based on the condition (l + 2×i) mod 2:
                If the result is 0, apply R_y(π * x[feature_index]) then R_z((π/2) * x[feature_index]).
                Otherwise, apply R_z((π/2) * x[feature_index]) then R_y(π * x[feature_index]).
          - After applying the rotations for all qubits in a layer, apply the entanglement block consisting of:
                1. Star entanglement: CZ between qubit 1 and qubits 2 through n_qubits.
                2. Ring entanglement: CZ between each qubit and its neighbor in a cyclic ring.
                3. Long-range entanglement: CZ between each qubit and the qubit at position ((i+6) mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}")

        # Loop over each layer
        for layer in range(self.layers):
            # Apply qubit-specific rotations
            for qubit in range(self.n_qubits):
                # Compute the feature index using a cyclic overlapping scheme with stride 6
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Determine rotation order using 1-indexed values for layer and qubit
                # Condition: if ((layer+1) + 2*(qubit+1)) mod 2 equals 0 then R_y followed by R_z; otherwise, reversed
                condition = ((layer + 1) + 2 * (qubit + 1)) % 2
                if condition == 0:
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])

            # Entanglement Block
            # Stage 1: Star Entanglement - Connect qubit 1 (index 0) with qubits 2 through n_qubits
            for i in range(1, self.n_qubits):
                qml.CZ(wires=[0, i])

            # Stage 2: Ring Entanglement - Connect each qubit i with qubit ((i+1) mod n_qubits)
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])

            # Stage 3: Long-range Entanglement - Connect each qubit i with qubit ((i+6) mod n_qubits)
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 6) % self.n_qubits])
