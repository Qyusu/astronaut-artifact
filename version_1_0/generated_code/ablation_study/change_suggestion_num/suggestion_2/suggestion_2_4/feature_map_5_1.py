import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Standardized Chain Reuploading Feature Map.

    This feature map encodes an 80-dimensional input vector into a 10-qubit quantum circuit by dividing
    the features into eight blocks (layers) of 10 features each. In every layer, data is encoded using RY rotations
    with an angle given by (β * π * feature_value), where β is a fixed scaling factor (default 1). After the rotations,
    a chain entanglement is applied using CNOT gates. The entanglement pattern alternates based on the layer index:
      - In odd-numbered layers (1, 3, 5, 7), a forward chain is applied (CNOT from qubit 0 → 1, 1 → 2, …, 8 → 9).
      - In even-numbered layers (2, 4, 6, 8), a reversed chain is applied (CNOT from qubit 9 → 8, 8 → 7, …, 1 → 0).

    The overall operation is defined as:

      |Φ(x)⟩ = U₈ U₇ ... U₁ |0⟩^(⊗10),

    where each layer Uⱼ (for j=1...8) acts as:
      For odd j: Uⱼ = (∏₍i=0₎⁸ CNOT(i, i+1)) [∏₍k=0₎⁹ RY(βπ x_{10(j-1)+k+1})]
      For even j: Uⱼ = (∏₍i=9₎¹ CNOT(i, i-1)) [∏₍k=0₎⁹ RY(βπ x_{10(j-1)+k+1})]

    Note: The input features should be normalized to [0,1] to fully leverage the π scaling in the RY rotations.
    """

    def __init__(self, n_qubits: int, beta: float = 1.0, n_layers: int = 8) -> None:
        """Initialize the Standardized Chain Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input and 8 layers, this should be 10.
            beta (float, optional): Fixed scaling parameter for the RY rotations. Default is 1.0.
            n_layers (int, optional): Number of reuploading layers. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the Standardized Chain Reuploading Feature Map circuit.

        The procedure is as follows:
          1. Split the input vector x (of length n_qubits * n_layers) into n_layers blocks of n_qubits features each.
          2. For each layer:
             a. Apply RY rotations on each qubit with an angle = beta * π * x_feature.
             b. Apply a chain entanglement using CNOT gates. The entanglement pattern alternates:
                - Forward chain for odd-numbered layers: CNOT from qubit 0 → 1, 1 → 2, …, n_qubits-2 → n_qubits-1.
                - Reverse chain for even-numbered layers: CNOT from qubit n_qubits-1 → n_qubits-2, …, 1 → 0.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,). For example, for a 10-qubit system with 8 layers, x must have length 80.
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_qubits * n_layers ({expected_features}).")

        # Loop over each layer
        for layer in range(self.n_layers):
            offset: int = layer * self.n_qubits
            # Apply RY rotations to encode the features of the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                angle: float = self.beta * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Apply chain entanglement with alternating patterns
            if (layer + 1) % 2 == 1:
                # Odd-numbered layer: forward chain entanglement, from qubit 0 -> 1, 1 -> 2, ..., n_qubits-2 -> n_qubits-1
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])
            else:
                # Even-numbered layer: reverse chain entanglement, from qubit n_qubits-1 -> n_qubits-2, ..., 1 -> 0
                for ctrl in range(self.n_qubits - 1, 0, -1):
                    qml.CNOT(wires=[ctrl, ctrl - 1])
