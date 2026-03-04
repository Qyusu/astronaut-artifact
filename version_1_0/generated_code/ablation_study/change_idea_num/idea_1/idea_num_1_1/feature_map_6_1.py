import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class NonOverlappingUniformDualAxisStarFeatureMap(BaseFeatureMap):
    """Non-Overlapping Uniform Dual-Axis Star Feature Map.

    This feature map encodes 80 PCA-reduced features by dividing the input into 4 non-overlapping
    blocks of 20 features each. In each block, the 10 qubits are encoded using a fixed sequence of rotations:
    first an RZ gate followed by an RY gate. The rotation angles are linearly determined by the corresponding
    input features and scaled by 2π. After the rotations, a uniform star entanglement layer is applied using
    controlled-Z (CZ) gates, where a designated central qubit (mapped to qubit 0 in 0-indexing) is coupled to every
    other qubit. The overall unitary transformation is formed as the sequential product of these four blocks,
    yielding a quantum state |Φ(x)⟩ used for kernel evaluation in QSVM classification.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 4, scaling_factor: float = 2 * np.pi) -> None:
        """Initialize the Non-Overlapping Uniform Dual-Axis Star Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            n_blocks (int, optional): Number of blocks the input features are partitioned into. Default is 4.
            scaling_factor (float, optional): Factor to scale the input features to rotation angles. Default is 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = n_blocks
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Non-Overlapping Uniform Dual-Axis Star Feature Map.

        The 80-dimensional input x is partitioned into 4 non-overlapping blocks of 20 features each. For each block k (k = 1,...,4):
          - Each of the 10 qubits is encoded with two rotations applied sequentially:
              1. An RZ rotation with angle = scaling_factor * x[20*(k-1) + 2j - 1] (using 1-indexed notation),
                 which corresponds to index (20*(k-1) + 2*j - 1) in 1-indexed math and index (20*(k-1) + 2*j - 2) in 0-indexing.
              2. An RY rotation with angle = scaling_factor * x[20*(k-1) + 2j] (1-indexed), corresponding to index (20*(k-1) + 2*j - 1) in 0-indexing.
            In this implementation, we use 0-indexing so that for qubit j (with j = 0,...,9):
              - RZ rotation uses feature x[block_offset + 2*j] (corresponding to x_{20*(k-1)+2j-1} in 1-indexed notation),
              - RY rotation uses feature x[block_offset + 2*j + 1] (corresponding to x_{20*(k-1)+2j}).
          - Following the rotation layer, a uniform star entanglement is applied by using controlled-Z (CZ) gates
            between the designated central qubit (qubit 0) and every other qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        for block in range(self.n_blocks):
            block_offset = block * 20  # Each block has 20 features
            for j in range(self.n_qubits):
                # For 0-indexed qubit j:
                # RZ rotation uses feature at index: block_offset + 2*j
                # RY rotation uses feature at index: block_offset + 2*j + 1
                angle_rz = self.scaling_factor * x[block_offset + 2 * j]
                angle_ry = self.scaling_factor * x[block_offset + 2 * j + 1]
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RY(phi=angle_ry, wires=[j])
            
            # Apply uniform star entanglement: central qubit (qubit 0) entangled with all others via CZ gates
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
