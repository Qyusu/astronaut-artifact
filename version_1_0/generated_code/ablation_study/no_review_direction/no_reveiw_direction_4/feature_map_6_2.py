import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class IntraLayerParityRotationInterleavedEntanglementFeatureMap(BaseFeatureMap):
    """
    Intra-Layer Parity Rotation with Interleaved Entanglement Feature Map.

    This feature map encodes an 80-dimensional input vector into a quantum state over multiple layers.
    For each layer l (from 1 to 8) and each qubit i (from 1 to 10), the feature index is computed as:
        k(l,i) = (((l - 1) * 7 + (i - 1)) mod 80) + 1
    In the implementation, we use 0-indexing such that the feature index for a given layer and qubit is computed as:
        feature_index = ((layer * stride) + qubit) mod 80
    where layer and qubit iterate over 0-indexed values.

    The rotation operation applied to each qubit in each layer depends on its parity (using 1-based indexing):
    - If the qubit index (i) is odd, the rotation is R_y(π * x[k]) followed by R_z((π/2) * x[k]).
    - If the qubit index (i) is even, the rotation order is reversed: R_z((π/2) * x[k]) followed by R_y(π * x[k]).

    After the rotations in each layer, a fixed entanglement block is applied with the following sequence:
      CZ(1,2), CZ(2,3), CZ(1,4), CZ(4,5), CZ(1,6), CZ(6,7), CZ(1,8), CZ(8,9), CZ(1,10), CZ(10,1).
    Here, qubit labels are given in 1-based indexing; in the implementation they are mapped to 0-based wires.

    Overall, the feature map is constructed as:
      |Φ(x)⟩ = ∏(l=1 to 8) [ U_ent^(l) ∏(i=1 to 10) U_rot^(l,i)(x) ] |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 7) -> None:
        """
        Initialize the Intra-Layer Parity Rotation with Interleaved Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. The design is independent of this number but will be executed on a 10-qubit simulator.
            layers (int, optional): Number of layers in the feature map. Defaults to 8.
            stride (int, optional): Stride for cyclic feature reuploading. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Intra-Layer Parity Rotation with Interleaved Entanglement Feature Map.

        For each layer l (0-indexed) and each qubit i (0-indexed), the feature index is computed as:
            feature_index = ((l * stride) + i) mod 80
        The rotation applied to qubit i is determined by its parity in 1-based indexing:
            - If (i+1) is odd: first R_y(π * x[feature_index]), then R_z((π/2) * x[feature_index]).
            - If (i+1) is even: first R_z((π/2) * x[feature_index]), then R_y(π * x[feature_index]).

        After single-qubit rotations, a fixed entanglement block is applied in the following order (converted to 0-based wires):
            CZ(0,1), CZ(1,2), CZ(0,3), CZ(3,4), CZ(0,5), CZ(5,6), CZ(0,7), CZ(7,8), CZ(0,9), CZ(9,0).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Iterate over each layer
        for layer in range(self.layers):
            # Apply single-qubit rotation gates based on qubit parity
            for qubit in range(self.n_qubits):
                # Compute the corresponding feature index (0-indexed)
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Use 1-based indexing for parity determination: qubit+1 is odd or even
                if ((qubit + 1) % 2) == 1:
                    # For odd-indexed qubits: apply R_y then R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # For even-indexed qubits: apply R_z then R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])

            # Apply the interleaved entanglement block
            # Original entanglement pairs in 1-based indexing:
            # (1,2), (2,3), (1,4), (4,5), (1,6), (6,7), (1,8), (8,9), (1,10), (10,1)
            # Converted to 0-based indexing:
            entanglement_pairs = [
                (0, 1),
                (1, 2),
                (0, 3),
                (3, 4),
                (0, 5),
                (5, 6),
                (0, 7),
                (7, 8),
                (0, 9),
                (9, 0)
            ]
            for pair in entanglement_pairs:
                qml.CZ(wires=[pair[0], pair[1]])
