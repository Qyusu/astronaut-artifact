import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedMultiAxisBlockRotationFeatureMap(BaseFeatureMap):
    """Interleaved Multi-Axis Block Rotation Feature Map.

    This feature map partitions the 80-dimensional input into 10 blocks (one per qubit), where each block consists
    of 8 features. For each block (corresponding to a single qubit), the encoding is performed along three different
    rotational axes sequentially: first using R_z rotations, followed by an entanglement layer, then R_x rotations, another
    entanglement layer, and finally R_y rotations. Each individual rotation is performed with an angle of 2π multiplied
    by the corresponding normalized feature value. The entanglement layers are implemented as a ring of CNOT gates that
    couple adjacent qubits. This design spreads the encoded information over the full Bloch sphere and leverages shallow
    entanglement layers to enhance noise resilience on NISQ devices.

    The overall unitary applied can be expressed as:
      U(x) = U_E^(2) [ ⨂_(q=1)^10 R_y^(q)(2π x^(q)) ] U_E^(1) [ ⨂_(q=1)^10 R_x^(q)(2π x^(q)) ] [ ⨂_(q=1)^10 R_z^(q)(2π x^(q)) ]
    where, for each qubit q, the block rotation is defined as:
      R_*^(q)(2π x^(q)) = ∏_(i=1)^8 R_*(2π x_(8*q + i))
    """

    def __init__(self, n_qubits: int = 10, block_size: int = 8) -> None:
        """Initialize the Interleaved Multi-Axis Block Rotation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            block_size (int, optional): Number of features per block. For an 80-dimensional input with 10 qubits, default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Multi-Axis Block Rotation Feature Map.

        The 80-dimensional input (or, more generally, an input of dimension n_qubits*block_size) is partitioned into
        n_qubits blocks, each containing block_size features. For each qubit q (mapping to a block):
          1. Apply a sequence of R_z rotations for all features in the block with angles 2π * feature_value.
          2. Execute an entanglement layer using a ring of CNOT gates across qubits.
          3. Apply a sequence of R_x rotations for the same block of features.
          4. Execute another entanglement layer using a ring of CNOT gates.
          5. Finally, apply a sequence of R_y rotations for the same block of features.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * block_size,). For default parameters, shape is (80,).
        """
        expected_features = self.n_qubits * self.block_size
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be {expected_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Stage 1: Apply R_z rotations for each block (qubit)
        for qubit in range(self.n_qubits):
            block_start = qubit * self.block_size
            for i in range(self.block_size):
                angle = two_pi * x[block_start + i]
                qml.RZ(phi=angle, wires=[qubit])

        # First entanglement layer: ring of CNOT gates
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

        # Stage 2: Apply R_x rotations for each block (qubit)
        for qubit in range(self.n_qubits):
            block_start = qubit * self.block_size
            for i in range(self.block_size):
                angle = two_pi * x[block_start + i]
                qml.RX(phi=angle, wires=[qubit])

        # Second entanglement layer: ring of CNOT gates
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

        # Stage 3: Apply R_y rotations for each block (qubit)
        for qubit in range(self.n_qubits):
            block_start = qubit * self.block_size
            for i in range(self.block_size):
                angle = two_pi * x[block_start + i]
                qml.RY(phi=angle, wires=[qubit])
