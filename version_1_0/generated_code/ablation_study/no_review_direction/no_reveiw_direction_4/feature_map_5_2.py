import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PatternedAlternatingRotationReversedEntanglementFeatureMap(BaseFeatureMap):
    """
    Patterned Alternating Rotation with Reversed Entanglement Blocks Feature Map.

    This feature map encodes an 80-dimensional input vector into a quantum state by re-uploading the features
    via 8 layers using a cyclic overlapping block with a stride of 8. For each layer l (l = 1,...,8) and qubit i
    (i = 1,...,10), the feature index is defined as:
        k(l,i) = (((l-1) * 8 + (i-1)) mod 80) + 1
    In our 0-indexed implementation, the feature index is computed as:
        feature_index = ((layer * stride) + qubit) mod 80

    The rotation operations are applied in a patterned sequence:
      - For layers 1,2,5,6 (layer indices 0,1,4,5):
            Rotation Order A: R_y(π * x[feature_index]) followed by R_z((π/2) * x[feature_index])
      - For layers 3,4,7,8 (layer indices 2,3,6,7):
            Rotation Order B: R_z((π/2) * x[feature_index]) followed by R_y(π * x[feature_index])

    The entanglement blocks are also alternated:
      - For layers 1,2,5,6 (pattern A):
            First execute ring entanglement (CZ gates connecting each qubit i to (i+1) mod n_qubits),
            then star entanglement (CZ gates connecting qubit 0 with every other qubit).
      - For layers 3,4,7,8 (pattern B):
            First execute star entanglement,
            then ring entanglement.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 8) -> None:
        """
        Initialize the Patterned Alternating Rotation with Reversed Entanglement Blocks Feature Map.

        Args:
            n_qubits (int): Number of qubits. The design is general, but it will be executed on a 10-qubit simulator.
            layers (int, optional): Number of layers for feature reuploading. Defaults to 8.
            stride (int, optional): Stride for the cyclic overlapping block. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Patterned Alternating Rotation with Reversed Entanglement Blocks Feature Map.

        The 80-dimensional input vector is embedded through 8 layers. For each layer and each qubit, the feature
        index is computed as:
            feature_index = ((layer * stride) + qubit) mod 80
        Depending on the layer, the rotation gates are applied in one of two sequences, and the entanglement block
        is arranged in a reversed order.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Process each layer
        for layer in range(self.layers):
            # Apply rotation gates to each qubit based on the cyclic overlapping feature index
            for qubit in range(self.n_qubits):
                feature_index: int = ((layer * self.stride) + qubit) % 80
                feature_value: float = x[feature_index]

                # Determine the rotation order based on the layer pattern
                if layer in (0, 1, 4, 5):
                    # Layers 1,2,5,6 (Rotation Order A): R_y then R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # Layers 3,4,7,8 (Rotation Order B): R_z then R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply the entanglement block for the current layer
            if layer in (0, 1, 4, 5):
                # Pattern A entanglement: ring entanglement followed by star entanglement
                # Ring entanglement: Connect each qubit with its neighbor in a cyclic manner
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
                # Star entanglement: Connect qubit 0 with all other qubits
                for target in range(1, self.n_qubits):
                    qml.CZ(wires=[0, target])
            else:
                # Pattern B entanglement: star entanglement followed by ring entanglement
                # Star entanglement: Connect qubit 0 with all other qubits
                for target in range(1, self.n_qubits):
                    qml.CZ(wires=[0, target])
                # Ring entanglement: Connect each qubit with its cyclic neighbor
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
