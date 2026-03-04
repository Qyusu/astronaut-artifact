import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockLevelMultiAxisFeatureMap(BaseFeatureMap):
    """
    Block-Level Multi-Axis Feature Map.

    This feature map encodes an 80-dimensional input (normalized in [0,1]) into a quantum state on a 10-qubit system.
    The input is divided into 10 disjoint blocks, each containing 8 features. For every qubit, the encoding is performed
    by applying a sequential series of rotations. For each block corresponding to qubit q, the rotations are:
        RZ(2π * x[8*q + 0]), RX(2π * x[8*q + 1]), RZ(2π * x[8*q + 2]), RX(2π * x[8*q + 3]),
        RZ(2π * x[8*q + 4]), RX(2π * x[8*q + 5]), RZ(2π * x[8*q + 6]), RX(2π * x[8*q + 7]).
    After the individual qubit encodings, a global entanglement layer is applied using controlled-Z (CZ) gates.
    The global entanglement can be configured in two modes:
        - 'star' (default): Qubit 0 is entangled with every other qubit.
        - 'full': Every pair of qubits is entangled.

    Args:
        n_qubits (int, optional): Number of qubits. Defaults to 10.
        global_entanglement_mode (str, optional): The global entanglement mode, either 'star' or 'full'.
                                                  Defaults to 'star'.
    """

    def __init__(self, n_qubits: int = 10, global_entanglement_mode: str = 'star') -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.global_entanglement_mode: str = global_entanglement_mode.lower()

        # Validate the global entanglement mode
        if self.global_entanglement_mode not in ['star', 'full']:
            raise ValueError("global_entanglement_mode must be either 'star' or 'full'.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Block-Level Multi-Axis Feature Map.

        The 80-dimensional input is divided into 10 blocks of 8 features each. For qubit q (0-indexed), the features
        used are x[8*q] to x[8*q+7]. The rotation sequence for each qubit is as follows:
          - For i = 0, 2, 4, 6 (1st, 3rd, 5th, 7th features): apply RZ(2π * feature).
          - For i = 1, 3, 5, 7 (2nd, 4th, 6th, 8th features): apply RX(2π * feature).
        After these local rotations, a global entanglement layer is applied using controlled-Z (CZ) gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (n_qubits*8), but got {x.shape[0]}.")

        # Apply block-level multi-axis rotations for each qubit
        for qubit in range(self.n_qubits):
            for i in range(8):
                feature_index = qubit * 8 + i
                angle = 2 * np.pi * float(x[feature_index])
                # Use RZ for odd-numbered rotations (1st, 3rd, etc.) and RX for even-numbered rotations
                # Note: with 0-indexing, even indices (0,2,4,6) correspond to odd-numbered rotations
                if i % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # Apply the global entanglement layer using controlled-Z (CZ) gates
        if self.global_entanglement_mode == 'star':
            # Star-connected configuration: entangle qubit 0 with every other qubit
            for qubit in range(1, self.n_qubits):
                qml.CZ(wires=[0, qubit])
        elif self.global_entanglement_mode == 'full':
            # Full pairwise entanglement: entangle every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
        # End of circuit construction. No measurement operations are included.