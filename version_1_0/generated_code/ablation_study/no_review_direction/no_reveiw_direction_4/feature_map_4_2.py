import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicProbabilisticRotationHybridEntanglementFeatureMap(BaseFeatureMap):
    """
    Dynamic Probabilistic Rotation Hybrid Entanglement Feature Map.

    This feature map embeds an 80-dimensional feature vector through 8 layers using a cyclic overlapping block strategy with a stride of 7.
    For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ 10), the feature index is computed as:
        k(l,i) = (((l-1)*7 + (i-1)) mod 80) + 1
    In the Python implementation (with 0-indexing), the feature index is given by:
        feature_index = ((layer * stride) + qubit) % 80
    A fixed pseudo-random sequence determines the order of rotations:
      - Layers 1, 4, 5, and 8 (i.e., 0-indexed layers 0, 3, 4, 7) use Order A:
            R_y(π * x_k) followed by R_z((π/2) * x_k).
      - Layers 2, 3, 6, and 7 (i.e., 0-indexed layers 1, 2, 5, 6) use Order B:
            R_z((π/2) * x_k) followed by R_y(π * x_k).
    After the rotations in each layer, a uniform hybrid entanglement block is applied:
      - Star entanglement: CZ gates linking qubit 0 to all other qubits.
      - Ring entanglement: CZ gates connecting each qubit to its neighbor (with cyclic boundary conditions).

    This design captures both local and global quantum correlations using a non-trainable, linear encoding strategy.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 7) -> None:
        """
        Initialize the Dynamic Probabilistic Rotation Hybrid Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, the implementation
                            will be executed on a 10-qubit simulator.
            layers (int, optional): Number of layers for rotation reuploading. Defaults to 8.
            stride (int, optional): Stride for cyclic overlapping feature selection. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Creates the quantum circuit for the Dynamic Probabilistic Rotation Hybrid Entanglement Feature Map.

        The 80-dimensional input vector is embedded through 8 layers. In each layer, the feature index for qubit i is computed as:
            feature_index = ((layer * stride) + qubit) % 80
        A fixed rotation order is applied based on a predetermined pseudo-random sequence:
            - For layers 1, 4, 5, and 8 (0-indexed layers 0, 3, 4, 7): Order A -> R_y(π * x[feature_index]) then R_z((π/2) * x[feature_index])
            - For layers 2, 3, 6, and 7 (0-indexed layers 1, 2, 5, 6): Order B -> R_z((π/2) * x[feature_index]) then R_y(π * x[feature_index])
        Following the rotations in each layer, a hybrid entanglement block is applied which consists of:
            1. Star entanglement: applying CZ gates between qubit 0 and all other qubits.
            2. Ring entanglement: applying CZ gates between each qubit and its neighbor (with cyclic boundary conditions).

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Verify that the input feature vector has 80 elements
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Define fixed pseudo-random order: layers using Order A (R_y then R_z) and Order B (R_z then R_y)
        # Order A layers (1-indexed: 1,4,5,8 --> 0-indexed: 0,3,4,7)
        order_a_layers = {0, 3, 4, 7}
        # Order B layers (1-indexed: 2,3,6,7 --> 0-indexed: 1,2,5,6)
        # Note: Alternatively, could use an if-else structure instead of set membership

        for layer in range(self.layers):
            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                if layer in order_a_layers:
                    # Order A: R_y followed by R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # Order B: R_z followed by R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply hybrid entanglement block after the rotations in the current layer
            # Star entanglement: apply CZ gates between qubit 0 and all other qubits
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])

            # Ring entanglement: apply CZ gates between each qubit and its neighbor (with cyclic boundary conditions)
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, target])
