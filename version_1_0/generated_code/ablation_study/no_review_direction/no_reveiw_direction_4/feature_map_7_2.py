import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class Stride6DeterministicAlternatingRotationStructuredEntanglementFeatureMap(BaseFeatureMap):
    """
    Stride-6 Deterministic Alternating Rotation with Structured Entanglement Feature Map.

    This feature map embeds an 80-dimensional input vector into a quantum state using 8 layers on a quantum device (executed on a 10-qubit simulator).
    For each layer l (l = 1,...,8) and each qubit i (i = 1,...,10), the feature index is defined as:
        k(l,i) = (((l-1)*6 + (i-1)) mod 80) + 1
    (In this implementation, we use 0-indexing so that the feature index is computed as ((layer*stride) + qubit) mod 80.)

    The rotation order in each layer is determined solely by the layer parity:
      - If the layer is odd (1-indexed), each qubit undergoes an R_y rotation with angle π*x[k] followed by an R_z rotation with angle (π/2)*x[k].
      - If the layer is even (1-indexed), the order is reversed: first R_z then R_y.

    After the rotations, a fixed structured entanglement block is applied in every layer. The entanglement consists of:
      - Ring entanglement: applying CZ gates between each qubit i and its neighbor ((i mod 10) + 1), followed by
      - Star entanglement: connecting qubit 1 (0-indexed qubit 0) with all other qubits.

    The overall circuit is given by:
        |Φ(x)⟩ = ∏_{l=1}^{8} [ U_ent ∏_{i=1}^{10} U_rot^(l,i)(x) ] |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 6) -> None:
        """
        Initialize the Stride-6 Deterministic Alternating Rotation with Structured Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of layers. Defaults to 8.
            stride (int, optional): Stride for cyclic overlapping block. Defaults to 6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Stride-6 Deterministic Alternating Rotation with Structured Entanglement Feature Map.

        For each layer l (0-indexed representing 1-indexed layers 1 to 8) and qubit i (0-indexed):
          - Compute the feature index: feature_index = ((layer * stride) + qubit) mod 80
          - For odd layers (1-indexed), apply R_y(π*x[feature_index]) followed by R_z((π/2)*x[feature_index]).
          - For even layers (1-indexed), apply R_z((π/2)*x[feature_index]) followed by R_y(π*x[feature_index]).

        After the rotations in each layer, apply the following structured entanglement block uniformly:
          1. Ring entanglement: Apply CZ gates between each qubit i and its neighbor ((i+1) mod n_qubits).
          2. Star entanglement: Apply CZ gates connecting qubit 0 with every other qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Loop over each layer
        for layer in range(self.layers):
            # Apply single-qubit rotations for each qubit
            for qubit in range(self.n_qubits):
                # Compute the feature index using the stride-based cyclic formula
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Determine rotation order based on layer parity (using 1-indexed logic):
                # Odd layer: R_y then R_z; Even layer: R_z then R_y
                if ((layer + 1) % 2) == 1:  # Odd layer
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:  # Even layer
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply the fixed structured entanglement block
            # First, ring entanglement: connect each qubit i with its neighbor ((i+1) mod n_qubits)
            for i in range(self.n_qubits):
                neighbor = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, neighbor])

            # Then, star entanglement: connect qubit 0 with every other qubit
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
