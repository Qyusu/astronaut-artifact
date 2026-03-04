import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StatisticallyGuidedRefinedCrossGroupFeatureMap(BaseFeatureMap):
    """
    Statistically Guided Refined Cross-Group Feature Map.

    This feature map encodes an 80-dimensional normalized input into a quantum circuit using a 10-qubit system.
    The input is divided into 8 sequential blocks of 10 features each. For each block:
      - An RY rotation is applied to each qubit with an angle of π times the corresponding feature value.
      - A cyclic entanglement layer is applied by performing CZ gates between adjacent qubits in a ring topology.
      - For blocks with an odd index (i.e., when l mod 2 equals 1), an additional sublayer of CZ gates is applied
        between the qubit pairs (1,6), (2,7), (3,8), (4,9), and (5,10) (in 1-indexed notation), which corresponds to
        the pairs (0,5), (1,6), (2,7), (3,8), and (4,9) in 0-indexed notation.

    Args:
        n_qubits (int): Number of qubits. Although the design is modular, the simulator will run on 10 qubits.
        reps (int, optional): Number of blocks (layers) to apply. Default is 8.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Statistically Guided Refined Cross-Group Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            reps (int, optional): Number of blocks (layers). Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Statistically Guided Refined Cross-Group Feature Map.

        Steps for each block (layer l):
          1. Apply RY rotations on all qubits where the rotation angle is π times the feature value.
          2. Apply cyclic CZ entanglement in a ring topology: each qubit i is entangled with qubit (i+1) mod n_qubits.
          3. If the block index l is odd, apply an extra sublayer of CZ gates on the pairs:
             (0,5), (1,6), (2,7), (3,8), and (4,9), corresponding to the designated inter-qubit correlations.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Validate input dimension: expected length is reps * n_qubits
        expected_length = self.n_qubits * self.reps
        if len(x) != expected_length:
            raise ValueError(f"Expected input length {expected_length}, but got {len(x)}.")

        # Define the extra CZ pairs for odd-indexed layers (0-indexed mapping of (1,6), (2,7), (3,8), (4,9), (5,10))
        extra_cz_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # Process each block (layer)
        for layer in range(self.reps):
            # 1. Apply RY rotations for current block
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * float(x[feature_index])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Apply cyclic entanglement: ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. For odd-indexed layers, apply additional CZ gates on predefined pairs
            if layer % 2 == 1:
                for pair in extra_cz_pairs:
                    qml.CZ(wires=[pair[0], pair[1]])
