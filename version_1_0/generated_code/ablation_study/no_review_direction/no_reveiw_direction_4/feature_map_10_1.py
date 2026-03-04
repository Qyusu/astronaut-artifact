import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class Stride8WithLPlusIModRotationAndAugmentedLongRangeEntanglementFeatureMap(BaseFeatureMap):
    """
    Stride-8 with (l+i) Mod Rotation and Augmented Long-range Entanglement Feature Map.

    This feature map cyclically reuploads an 80-dimensional normalized input vector into an 8-layer quantum circuit.
    For each layer l (l = 1, …, 8) and each qubit i (i = 1, …, n_qubits), the feature index is computed as:
        k(l,i) = (((l - 1) * 8 + (i - 1)) mod 80) + 1
    In the code (using 0-indexing), the feature index is computed as:
        feature_index = ((layer * stride) + qubit) mod 80
    where stride is set to 8.

    The rotation order on each qubit is determined by (l + i) mod 2 (with l and i in 1-indexed notation):
        - If (l + i) mod 2 == 0: apply R_y(pi*x_k) followed by R_z((pi/2)*x_k).
        - Otherwise: apply R_z((pi/2)*x_k) followed by R_y(pi*x_k).

    The entanglement block in each layer consists of three parts:
      1. Star Entanglement: Apply CZ gates connecting qubit 1 (wire 0) to every other qubit.
      2. Ring Entanglement: Apply CZ gates connecting each qubit i with its immediate neighbor,
         where the last qubit is connected back to the first (circular connectivity).
      3. Augmented Long-range Entanglement: Additional CZ connections are applied between qubit pairs
         corresponding to (3,8) and (4,9) in 1-indexed notation (i.e. wires [2,7] and [3,8] in 0-indexed notation).

    The final quantum state is obtained by applying, for each layer, the rotations on every qubit followed by the entanglement block.
    Although the design is independent of the number of qubits, it is intended to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 8) -> None:
        """Initialize the feature map with the number of qubits, layers, and stride parameters.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the intended simulator).
            layers (int, optional): Number of layers in the circuit. Defaults to 8.
            stride (int, optional): Stride used for cyclic feature reupload. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The input vector x is expected to be an 80-dimensional NumPy array with values in [0, 1].
        For each layer (l = 1,...,8) and each qubit (i = 1,..., n_qubits):
          - Compute the feature index using:
                feature_index = (((l-1) * stride + (i-1)) mod 80)
          - Apply rotations on the qubit based on (l + i) mod 2:
                if (l+i) mod 2 == 0, then apply R_y(pi*x_k) followed by R_z((pi/2)*x_k);
                otherwise, apply R_z((pi/2)*x_k) followed by R_y(pi*x_k).
          - Follow the rotations by executing the entanglement block composed of:
                1. Star entanglement: CZ gates between qubit 1 (wire 0) and all other qubits,
                2. Ring entanglement: CZ gates connecting each qubit with its immediate neighbor in a circular fashion,
                3. Augmented long-range entanglement: additional CZ connections between qubit pairs corresponding to
                   (3,8) and (4,9) in 1-indexed notation (wires [2,7] and [3,8]).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}")

        # Loop over each layer
        for layer in range(self.layers):
            # Apply rotations for every qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the feature index using stride = 8
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Determine rotation order based on (l+i) mod 2, with l and i in 1-indexed form
                if (((layer + 1) + (qubit + 1)) % 2) == 0:
                    # If (l+i) mod 2 == 0: apply R_y followed by R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # Otherwise, apply R_z followed by R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])

            # Entanglement Block
            # Star Entanglement: Connect qubit 1 (wire 0) to every other qubit
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])

            # Ring Entanglement: Connect each qubit to its neighbor (circular connectivity)
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])

            # Augmented Long-range Entanglement:
            # CZ connection for qubit pair (3,8) in 1-indexed notation -> (2,7) in 0-indexed
            if self.n_qubits >= 8:
                qml.CZ(wires=[2, 7])
            # CZ connection for qubit pair (4,9) in 1-indexed notation -> (3,8) in 0-indexed
            if self.n_qubits >= 9:
                qml.CZ(wires=[3, 8])
