import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DeterministicQubitParityEnhancedRotationWithDynamicEntanglementInterleavingFeatureMap(BaseFeatureMap):
    """
    Deterministic Qubit-Parity Enhanced Rotation with Dynamic Entanglement Interleaving Feature Map.

    This feature map encodes an 80-dimensional input vector into a parameter-free quantum circuit
    consisting of 8 layers on a 10-qubit device. The encoding is done in a cyclic overlapping manner with
    a stride of 7, where for each layer l (l = 1,...,8) and each qubit i (i = 1,...,10), the feature index is
    computed as:
        k(l,i) = (((l-1) * 7 + (i-1)) mod 80) + 1
    (using 0-indexing in the code, the feature index becomes ((l * 7 + i) mod 80)).

    The rotation order is determined by comparing the qubit index parity with the layer:
      - If ((i mod 3) == (l mod 2)) holds (using 1-indexed values for comparison), then the qubit receives
        a R_y(π * x_k) gate followed by a R_z((π/2) * x_k) gate.
      - Otherwise, the order is reversed (R_z then R_y).

    For entanglement, a dynamic interleaving strategy is employed per layer:
      - For odd layers (l is odd), a star-first then ring sequence is applied:
            • Star: entangle qubit 1 with all other qubits (i.e., apply CZ between qubit 1 and qubits 2,...,10).
            • Ring: entangle adjacent qubits in a ring (i.e., apply CZ between each qubit i and (i+1) mod 10).
      - For even layers (l is even), the order is reversed: ring-first then star.

    Note: In the code below, qubit indices are converted from 1-indexing (described in the idea)
    to 0-indexing (used in PennyLane). Thus, qubit 1 becomes 0, qubit 2 becomes 1, and so on.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 7) -> None:
        """
        Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the current design).
            layers (int, optional): Number of layers in the circuit. Defaults to 8.
            stride (int, optional): Stride value for cyclic overlapping feature encoding. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map circuit.

        The input x must be an 80-dimensional NumPy array with values normalized in [0, 1].
        For each layer (indexed 0 to layers-1 corresponding to l = 1,...,8) and for each qubit (indexed 0 to n_qubits-1 corresponding to i = 1,...,10):
          - Compute the feature index as: feature_index = ((layer * stride + qubit) mod 80).
          - Determine the rotation order based on the condition: ( (qubit+1) mod 3 == (layer+1) mod 2 ).
            If true: apply R_y(π * x[feature_index]) then R_z((π/2) * x[feature_index]).
            Otherwise: apply R_z((π/2) * x[feature_index]) then R_y(π * x[feature_index]).

        After the rotations in each layer, a dynamic entanglement block is applied:
          - For odd layers (l odd, i.e., (layer+1) % 2 == 1):
                • Star-first: for i from 2 to 10 (0-indexed: 1 to n_qubits-1), apply CZ between qubit 1 (index 0) and qubit i.
                • Ring: for i from 1 to 10 (0-indexed: 0 to n_qubits-1), apply CZ between qubit i and qubit ((i+1) mod n_qubits).
          - For even layers (l even, i.e., (layer+1) % 2 == 0):
                • Ring-first then star: apply the ring sequence followed by the star sequence.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,) with elements in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}")

        # Loop through each layer
        for layer in range(self.layers):
            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the feature index (using 0-indexing) based on a cyclic overlapping scheme with stride 7
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Determine rotation order based on the condition using 1-indexed values:
                # if ((qubit+1) mod 3) equals ((layer+1) mod 2), then R_y followed by R_z; otherwise reversed.
                if ((qubit + 1) % 3) == ((layer + 1) % 2):
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])

            # Entanglement block: apply dynamic interleaving based on layer parity
            # Use (layer+1) to convert from 0-indexed layer to 1-indexed layer for parity checking
            if ((layer + 1) % 2) == 1:
                # Odd layer: star-first then ring
                # Star: entangle qubit 1 (index 0) with all other qubits
                for i in range(1, self.n_qubits):
                    qml.CZ(wires=[0, i])
                # Ring: entangle adjacent qubits in a ring
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Even layer: ring-first then star
                # Ring: entangle adjacent qubits in a ring
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
                # Star: entangle qubit 1 (index 0) with all other qubits
                for i in range(1, self.n_qubits):
                    qml.CZ(wires=[0, i])
