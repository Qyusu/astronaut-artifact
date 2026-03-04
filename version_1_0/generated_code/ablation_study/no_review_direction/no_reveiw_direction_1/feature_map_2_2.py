import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingDynamicBlockFeatureMap(BaseFeatureMap):
    """Overlapping Dynamic Block Feature Map.

    This feature map encodes an 80-dimensional input into a quantum circuit with 8 layers.
    The encoding strategy alternates between disjoint and overlapping feature partitions. In odd layers,
    the input vector is split into non-overlapping blocks (each of size equal to the number of qubits),
    whereas in even layers a fixed offset is applied to generate overlapping feature segments.

    Additionally, the rotation gate sequence is varied between layers: for odd layers the rotations are
    applied in the order RZ -> RX -> RY, while for even layers the order is RX -> RY -> RZ. After each layer's
    rotation operations, a ladder entangler (chain of CNOTs) is applied between adjacent qubits to promote
    inter-qubit correlations.

    The overall unitary U(x) is given by a product over layers:
      U(x) = \prod_{l=1}^{8} [U_E^(l) U_R^(l)(x,\delta_l)]
    where the rotation unitary for layer l is defined as
      U_R^(l)(x,\delta_l) = \bigotimes_{j=1}^{n_qubits} R_{O_l}(2\pi * x[((l-1)*n_qubits + j + \delta_l) mod 80])
    with \delta_l = 0 for odd layers and 5 for even layers.

    Note:
      - The expected input x is a NumPy array of shape (80,).
      - It is assumed that n_qubits * reps = 80, with the typical configuration being n_qubits=10 and reps=8.
    """

    def __init__(self, n_qubits: int, reps: int = 8, offset_even: int = 5) -> None:
        """Initialize the Overlapping Dynamic Block Feature Map.

        Args:
            n_qubits (int): Number of qubits. Typically 10 for an 80-dimensional input with 8 layers.
            reps (int, optional): Number of layers. Defaults to 8.
            offset_even (int, optional): Offset applied in even layers to create overlapping feature segments. Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.offset_even: int = offset_even

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit using overlapping dynamic blocks.

        The 80-dimensional input vector x is partitioned into layers. For each layer l (with 1-indexing):
          - If l is odd, a disjoint block of features is selected (no offset).
          - If l is even, an offset (typically 5) is added, resulting in overlapping feature segments.
        For each qubit in a given layer, a rotation gate sequence is applied with angles determined by the corresponding
        feature component (scaled by 2π). The rotation order alternates between layers:
          - Odd layers: RZ -> RX -> RY
          - Even layers: RX -> RY -> RZ
        After the rotation operations of each layer, a ladder entangler is applied via a chain of CNOT gates
        connecting adjacent qubits.

        Args:
            x (np.ndarray): Input data of shape (80,). It is expected that len(x) == n_qubits * reps.
        """
        expected_length = self.n_qubits * self.reps
        if len(x) != expected_length:
            raise ValueError(f"Input x must be of length {expected_length}, but got {len(x)}")

        # Loop over each layer
        for layer in range(self.reps):
            # Determine offset: 0 for odd layers (1-indexed odd) and offset_even for even layers (1-indexed even)
            delta = 0 if (layer % 2 == 0) else self.offset_even

            # Apply rotation sequence for every qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with modulo wrapping
                feature_index = (layer * self.n_qubits + qubit + delta) % expected_length
                angle = 2 * np.pi * x[feature_index]

                # Apply rotations in an order that depends on the layer parity
                if layer % 2 == 0:
                    # For odd layers (1-indexed), use RZ -> RX -> RY
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    # For even layers (1-indexed), use RX -> RY -> RZ
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])

            # Apply ladder entanglement: chain of CNOT gates between adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
