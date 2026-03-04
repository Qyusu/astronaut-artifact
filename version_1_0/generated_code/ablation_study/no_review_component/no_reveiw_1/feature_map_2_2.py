import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class CompositeBlockReuploadingIntermediateEntanglementFeatureMap(BaseFeatureMap):
    """Composite Block Reuploading with Intermediate Entanglement Feature Map.

    This feature map encodes an 80-dimensional input by splitting it into 10 blocks (one per qubit),
    with each block containing 8 features. The encoding is performed in two phases with an intermediary
    entanglement and Hadamard layer between them:
      1. First Phase (U_R1): For each qubit, the first 4 features of its block are encoded using consecutive
         R_z rotations with angles 2π * feature_value.
      2. Global Entanglement (U_ent): A ring of CNOT gates is applied to entangle adjacent qubits in a cyclic
         manner.
      3. Hadamard Layer (U_H): A Hadamard gate is applied on every qubit to diversify the computational basis.
      4. Second Phase (U_R2): For each qubit, the remaining 4 features of its block are encoded using
         consecutive R_y rotations with angles 2π * feature_value.

    The overall unitary is given by U(x) = U_R2(x) · U_H · U_ent · U_R1(x).
    """

    def __init__(self, n_qubits: int = 10, block_size: int = 8) -> None:
        """Initialize the Composite Block Reuploading with Intermediate Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits (blocks). For an 80-dimensional input, default is 10.
            block_size (int, optional): Number of features per block. Default is 8 (10 blocks * 8 features = 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input is divided into blocks, where each qubit encodes its block's features via two
        sequential encoding phases separated by an intermediate global entanglement and Hadamard layer.

        Phase 1 (U_R1):
          For each qubit b (block b), apply 4 consecutive R_z rotations using features x[8*b] to x[8*b+3] (scaled by 2π).

        Global Entanglement (U_ent):
          Apply a ring of CNOT gates connecting each qubit with its adjacent qubit (using modular arithmetic).

        Hadamard Layer (U_H):
          Apply a Hadamard gate on every qubit.

        Phase 2 (U_R2):
          For each qubit b, apply 4 consecutive R_y rotations using features x[8*b+4] to x[8*b+7] (scaled by 2π).

        Args:
            x (np.ndarray): Input data of shape (n_qubits * block_size,), expected to be 80-dimensional
                            (normalized to the range [0.0, 1.0]).
        """
        expected_features = self.n_qubits * self.block_size
        assert x.shape[0] == expected_features, f"Input data must have dimension {expected_features}, got {x.shape[0]}"

        two_pi = 2 * np.pi

        # Phase 1: Encode first half of each block using R_z rotations
        for qubit in range(self.n_qubits):
            # Calculate the starting index for this block
            start_index = qubit * self.block_size
            # Use the first 4 features for R_z rotations
            for i in range(4):
                feature_value = x[start_index + i]
                angle = two_pi * feature_value
                qml.RZ(phi=angle, wires=qubit)

        # Global Entanglement: Apply a ring of CNOT gates across all qubits
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

        # Intermediate Hadamard Layer: Apply Hadamard gate on every qubit
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=qubit)

        # Phase 2: Encode second half of each block using R_y rotations
        for qubit in range(self.n_qubits):
            start_index = qubit * self.block_size
            # Use the last 4 features for R_y rotations (indices 4 to 7)
            for i in range(4, 8):
                feature_value = x[start_index + i]
                angle = two_pi * feature_value
                qml.RY(phi=angle, wires=qubit)
