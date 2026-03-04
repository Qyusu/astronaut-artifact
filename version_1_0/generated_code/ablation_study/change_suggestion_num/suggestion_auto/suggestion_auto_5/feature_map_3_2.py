import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DeepSwapEnhancedRYFeatureMap(BaseFeatureMap):
    """
    Deep Swap-Enhanced RY Feature Map.

    This feature map encodes 80 normalized features into an 8-layer quantum circuit, where each layer operates on a 10-qubit segment.
    For each layer:
      1. Each qubit undergoes an RY rotation with angle equal to π times its corresponding feature value.
      2. A cyclic entanglement is applied by executing CZ gates between each qubit and its neighbor in a modular cycle (ring topology).
      3. For even-indexed layers (0, 2, 4, and 6), a fixed swap network is applied:
         predetermined qubit pairs (1 with 6, 2 with 7, 3 with 8, 4 with 9, and 5 with 10 in 1-indexed notation,
         corresponding to (0,5), (1,6), (2,7), (3,8), and (4,9) in 0-indexed notation) are swapped to enhance cross-layer correlations.

    Args:
        n_qubits (int): Number of qubits. Although the design is general, the circuit is executed on a 10-qubit simulator.
        reps (int, optional): Number of layers. Default is 8.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Deep Swap-Enhanced RY Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            reps (int, optional): Number of layers. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Deep Swap-Enhanced RY Feature Map.

        For each layer l (0 <= l < reps):
          - Apply RY rotations on each qubit using angles π * x[i] for the corresponding feature x[i].
          - Apply cyclic entanglement by applying CZ gates between qubit i and qubit (i+1) mod n_qubits (ring structure).
          - For even-indexed layers (l mod 2 == 0), apply a swap network over predefined qubit pairs:
            (1,6), (2,7), (3,8), (4,9), and (5,10) in 1-indexed notation
            which correspond to (0,5), (1,6), (2,7), (3,8), and (4,9) in 0-indexed notation.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Check that the input feature vector has the correct length (reps * n_qubits)
        expected_length = self.reps * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Expected input length {expected_length}, but got {len(x)}.")

        # Define the swap gate pairs (converted from 1-indexed to 0-indexed)
        swap_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # Iterate over each layer
        for layer in range(self.reps):
            # 1. Encode features via RY rotations on each qubit
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * float(x[feature_index])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Apply cyclic CZ entanglement (ring topology)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. For even-indexed layers, apply the fixed swap network
            if layer % 2 == 0:
                for pair in swap_pairs:
                    qml.SWAP(wires=[pair[0], pair[1]])
