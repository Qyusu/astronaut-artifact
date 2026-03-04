import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedGlobalLayeredFeatureMap(BaseFeatureMap):
    """Permutation Enhanced Global Layered Feature Map.

    This feature map divides the 80-dimensional input into 8 segments of 10 features each (for a 10-qubit system),
    corresponding to 8 layers. In each layer, every qubit undergoes a sequence of three rotations (RX, RY, RZ)
    with rotation angles computed as 2π multiplied by the corresponding normalized feature value. Following the rotations,
    a local entanglement stage is applied using a ring of CNOT gates coupling adjacent qubits. A fixed permutation
    operator, implemented as a series of SWAP gates (realizing a circulant permutation), then reshuffles the qubit
    order, enforcing diverse qubit pairings in subsequent operations. After processing all layers, a final global
    entanglement operator, composed of an all-to-all pattern of controlled-Z gates, is applied to mix information
    uniformly across all qubits.

    The overall unitary applied is given by:
      U(x) = U_G * [∏_{l=1}^{8} (P · U_E^(l) · U_R^(l)(x^(l)))]
    with
      U_R^(l)(x^(l)) = ⨂_{j=1}^{10} [R_x(2π x_{10(l-1)+j}) · R_y(2π x_{10(l-1)+j}) · R_z(2π x_{10(l-1)+j})]

    Note: All rotations are fixed (non-trainable) and computed linearly from the normalized input features.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Permutation Enhanced Global Layered Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_layers (int, optional): Number of layers. For an 80-dimensional input with 10 qubits, default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation Enhanced Global Layered Feature Map.

        The 80-dimensional input (or, more generally, an input of dimension n_layers*n_qubits) is partitioned
        into n_layers segments, each containing n_qubits features. In each layer, for every qubit j:
          1. Apply RX, RY, and RZ rotations with angles 2π * x[index], where index = l*n_qubits + j.
          2. Execute a local entanglement stage using a ring of CNOT gates coupling adjacent qubits.
          3. Apply a fixed permutation operator (implemented as a series of SWAP gates) that performs a circulant
             permutation of the qubits.
        After all layers, a global entanglement operator is applied using an all-to-all pattern of controlled-Z gates.

        Args:
            x (np.ndarray): Input data vector of shape (n_layers * n_qubits,). For default parameters, shape should be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be {expected_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Iterate over each layer
        for layer in range(self.n_layers):
            # Apply RX, RY, and RZ rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = two_pi * x[feature_index]
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
                qml.RZ(phi=angle, wires=qubit)

            # Local entanglement stage: apply a ring of CNOT gates coupling adjacent qubits
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

            # Fixed permutation operator: apply a circulant permutation via a series of SWAP gates
            for qubit in range(self.n_qubits - 1):
                qml.SWAP(wires=[qubit, qubit + 1])

        # Final global entanglement: apply all-to-all controlled-Z gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
