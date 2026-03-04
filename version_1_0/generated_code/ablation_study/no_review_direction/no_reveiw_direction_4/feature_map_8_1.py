import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class QubitEnhancedAdaptiveRotationWithBlendedEntanglementFeatureMap(BaseFeatureMap):
    """
    Qubit-Enhanced Adaptive Rotation with Blended Entanglement Feature Map.

    This feature map encodes an 80-dimensional input vector into a quantum circuit with 8 layers on a 10-qubit device.
    For each layer l (l = 1,...,8) and each qubit i (i = 1,...,10), a feature index is assigned according to:
        k(l,i) = (((l-1)*8 + (i-1)) mod 80) + 1
    In this implementation (using 0-indexing), the feature index is computed as:
        feature_index = ((layer * stride) + qubit) mod 80
    where stride is set to 8.

    The rotation gate order is qubit-dependent: for each layer l and qubit i (both 1-indexed),
      - If (l + i) is even, the qubit undergoes R_y(π·x_{k}) followed by R_z((π/2)·x_{k}).
      - If (l + i) is odd, the rotation order is reversed.

    After the rotations of each layer, a fixed entanglement block is applied. The entanglement pattern depends on the layer parity:
      - For odd layers (l odd):
            CZ(1,3), CZ(3,5), CZ(5,7), CZ(7,9), CZ(9,1),
            CZ(1,2), CZ(2,4), CZ(4,6), CZ(6,8), CZ(8,10).
      - For even layers (l even):
            CZ(1,2), CZ(2,3), CZ(1,4), CZ(4,5), CZ(1,6),
            CZ(6,7), CZ(1,8), CZ(8,9), CZ(1,10), CZ(10,1).
    In the code below, the qubit indices are converted to 0-indexing (e.g., qubit 1 becomes 0, qubit 10 becomes 9).

    The overall circuit is constructed as:
        |Φ(x)⟩ = ∏[l=1 to 8] [ U_ent^(l) ∏[i=1 to 10] U_rot^(l,i)(x) ] |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 8) -> None:
        """
        Initialize the Qubit-Enhanced Adaptive Rotation with Blended Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the current design).
            layers (int, optional): Number of layers in the circuit. Defaults to 8.
            stride (int, optional): Stride used to sample features from the input vector. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Generate the quantum circuit for the Qubit-Enhanced Adaptive Rotation with Blended Entanglement Feature Map.

        The input vector x must be an 80-dimensional NumPy array with values in [0,1].

        For each layer (indexed from 0 to layers-1, corresponding to l = 1,...,8) and for each qubit (indexed from 0 to n_qubits-1):
          - Compute the feature index as: feature_index = ((layer * stride) + qubit) % 80.
          - Determine the rotation order based on the parity of (layer + qubit):
                if (layer + qubit) % 2 == 0:
                    apply R_y(π * x[feature_index]) then R_z((π/2) * x[feature_index])
                else:
                    apply R_z((π/2) * x[feature_index]) then R_y(π * x[feature_index])

        After the rotations, apply a fixed entanglement block that depends on the layer parity:
          - For odd layers (l odd, i.e., when (layer % 2 == 0)):
                CZ(1,3), CZ(3,5), CZ(5,7), CZ(7,9), CZ(9,1),
                CZ(1,2), CZ(2,4), CZ(4,6), CZ(6,8), CZ(8,10).
          - For even layers (l even, i.e., when (layer % 2 == 1)):
                CZ(1,2), CZ(2,3), CZ(1,4), CZ(4,5), CZ(1,6),
                CZ(6,7), CZ(1,8), CZ(8,9), CZ(1,10), CZ(10,1).
        Note: Qubit labels are converted from 1-indexing to 0-indexing in the code.

        Args:
            x (np.ndarray): Input feature vector of shape (80,) with elements in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Loop through each layer
        for layer in range(self.layers):
            # Apply qubit-specific rotations
            for qubit in range(self.n_qubits):
                # Compute the feature index using the stride-based, cyclic formula
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Determine rotation order based on (layer + qubit) parity (1-indexed parity is equivalent to 0-indexed sum parity)
                if ((layer + qubit) % 2) == 0:
                    # If (l + i) is even: R_y then R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # If (l + i) is odd: R_z then R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply the fixed entanglement block based on layer parity
            if (layer % 2) == 0:
                # Odd layers (1-indexed): layer 1,3,5,... when (layer % 2 == 0)
                # Entanglement sequence: CZ(1,3), CZ(3,5), CZ(5,7), CZ(7,9), CZ(9,1)
                qml.CZ(wires=[0, 2])   # CZ(1,3)
                qml.CZ(wires=[2, 4])   # CZ(3,5)
                qml.CZ(wires=[4, 6])   # CZ(5,7)
                qml.CZ(wires=[6, 8])   # CZ(7,9)
                qml.CZ(wires=[8, 0])   # CZ(9,1)
                
                # Followed by: CZ(1,2), CZ(2,4), CZ(4,6), CZ(6,8), CZ(8,10)
                qml.CZ(wires=[0, 1])   # CZ(1,2)
                qml.CZ(wires=[1, 3])   # CZ(2,4)
                qml.CZ(wires=[3, 5])   # CZ(4,6)
                qml.CZ(wires=[5, 7])   # CZ(6,8)
                qml.CZ(wires=[7, 9])   # CZ(8,10)
            else:
                # Even layers (1-indexed): layer 2,4,6,... when (layer % 2 == 1)
                # Entanglement sequence: CZ(1,2), CZ(2,3), CZ(1,4), CZ(4,5), CZ(1,6),
                #                        CZ(6,7), CZ(1,8), CZ(8,9), CZ(1,10), CZ(10,1)
                qml.CZ(wires=[0, 1])   # CZ(1,2)
                qml.CZ(wires=[1, 2])   # CZ(2,3)
                qml.CZ(wires=[0, 3])   # CZ(1,4)
                qml.CZ(wires=[3, 4])   # CZ(4,5)
                qml.CZ(wires=[0, 5])   # CZ(1,6)
                qml.CZ(wires=[5, 6])   # CZ(6,7)
                qml.CZ(wires=[0, 7])   # CZ(1,8)
                qml.CZ(wires=[7, 8])   # CZ(8,9)
                qml.CZ(wires=[0, 9])   # CZ(1,10)
                qml.CZ(wires=[9, 0])   # CZ(10,1)
