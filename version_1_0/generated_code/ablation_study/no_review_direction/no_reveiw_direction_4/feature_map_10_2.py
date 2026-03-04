import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class Stride10WithLPlusIRotationAndExtendedDualEntanglementPathwaysFeatureMap(BaseFeatureMap):
    """
    Stride-10 with (l+i) Rotation and Extended Dual Entanglement Pathways Feature Map.

    This feature map embeds an 80-dimensional normalized input vector over 8 layers using a cyclic overlapping strategy with a stride of 10.
    For each layer l (l = 1,…,8) and qubit i (i = 1,…, n_qubits), the feature index is computed as:
        k(l,i) = (((l-1)*10 + (i-1)) mod 80) + 1
    which, in 0-indexed Python terms, is computed as:
        feature_index = ((layer * stride) + qubit) % 80

    The rotation order for each qubit is determined by (l+i) mod 2 (with l and i in 1-indexed notation):
        - If (l+i) mod 2 == 0: the qubit undergoes an R_y rotation with angle π·x_k followed by an R_z rotation with angle (π/2)·x_k
        - If (l+i) mod 2 == 1: the order is reversed (R_z followed by R_y)

    The entanglement block in each layer is composed of three parts:
      1. Star Entanglement: Apply CZ gates connecting qubit 1 (wire 0) to every other qubit.
      2. Ring Entanglement: Apply CZ gates connecting each qubit to its immediate neighbor in a cyclic (ring) formation.
      3. Extra Sparse Long-Range Connections: Apply additional CZ gates between qubit pairs (in 1-indexed notation):
           (2,7), (3,8), (4,9), and (5,10), corresponding to wires [1,6], [2,7], [3,8], and [4,9] in 0-indexed notation.

    Although the design is agnostic to the number of qubits, it is intended to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 10) -> None:
        """Initialize the feature map with parameters.

        Args:
            n_qubits (int): Number of qubits (should be at least 10 for this design).
            layers (int, optional): Number of layers in the circuit. Defaults to 8.
            stride (int, optional): Stride used for cyclic feature reupload. Defaults to 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The input vector x is expected to be an 80-dimensional numpy array with values in [0, 1].
        For each layer (l = 1,...,8) and each qubit (i = 1,..., n_qubits):
          - Compute the feature index as: feature_index = (((l-1)*stride + (i-1)) mod 80)
          - If (l+i) mod 2 == 0 (using 1-indexing), apply R_y followed by R_z with the angles π·x and (π/2)·x respectively.
          - Otherwise, apply R_z followed by R_y.
        After applying the rotations on all qubits in a layer, the entanglement block is applied consisting of:
          1. Star entanglement: CZ gates from qubit 1 (wire 0) to all other qubits.
          2. Ring entanglement: CZ gates connecting each qubit to its immediate neighbor in a cyclic manner.
          3. Extra sparse long-range connections: CZ gates between the qubit pairs (2,7), (3,8), (4,9), and (5,10)
             (i.e. wires [1,6], [2,7], [3,8], and [4,9] in 0-indexed notation), if available.

        Args:
            x (np.ndarray): An 80-dimensional input feature vector.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}")

        # Loop over each layer
        for layer in range(self.layers):
            # Apply rotation gates for every qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute feature index using a stride of 10
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Determine rotation order using (l+i) mod 2 with 1-indexed values
                if (((layer + 1) + (qubit + 1)) % 2) == 0:
                    # If even: Apply R_y followed by R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # If odd: Apply R_z followed by R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])

            # Entanglement Block for the current layer
            # 1. Star Entanglement: Connect qubit 1 (wire 0) to every other qubit
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])

            # 2. Ring Entanglement: Connect each qubit to its immediate neighbor in a cyclic fashion
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])

            # 3. Extra Sparse Long-Range Connections
            # (2,7): 1-indexed -> wires [1,6]
            if self.n_qubits >= 7:
                qml.CZ(wires=[1, 6])
            # (3,8): 1-indexed -> wires [2,7]
            if self.n_qubits >= 8:
                qml.CZ(wires=[2, 7])
            # (4,9): 1-indexed -> wires [3,8]
            if self.n_qubits >= 9:
                qml.CZ(wires=[3, 8])
            # (5,10): 1-indexed -> wires [4,9]
            if self.n_qubits >= 10:
                qml.CZ(wires=[4, 9])
