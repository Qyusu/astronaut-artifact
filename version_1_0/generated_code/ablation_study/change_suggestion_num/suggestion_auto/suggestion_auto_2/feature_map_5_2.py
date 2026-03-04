import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridDirectInterleavedEncodingFeatureMap(BaseFeatureMap):
    """Hybrid Direct-Interleaved Encoding with Augmented Local and Global Entanglement Feature Map.

    This feature map implements a hybrid encoding strategy that partitions
    the 80 input features into two equal halves:
      - The first half (features 0 to 39) is encoded directly: each of the 10 qubits
        receives 4 contiguous features (e.g., qubit 0 encodes features 0-3), capturing local correlations.
      - The second half (features 40 to 79) is encoded in a round-robin interleaved manner:
        each qubit i encodes features 40 + i, 40 + i + 10, 40 + i + 20, and 40 + i + 30,
        capturing global interactions.

    On each qubit, a total of 8 rotation gates are applied sequentially in a cyclic order
    (Rx, Ry, Rz, Rx, Ry, Rz, Rx, Ry) with rotation angles given by π * x (optionally scaled
    by a fixed scaling factor). This non-trainable, linear encoding is followed by two entanglement
    layers:
      1. A local entanglement layer: a ring of CNOT gates connecting adjacent qubits.
      2. A global entanglement layer: CZ gates applied between every pair of qubits (complete graph).
    
    Note: Although the general idea can be extended to different numbers of qubits, the input data
    is assumed to be of dimension 80 (i.e., 8 features per qubit) and the circuit will be executed
    on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scaling_factor: float = 1.0) -> None:
        """Initialize the Hybrid Direct-Interleaved Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            scaling_factor (float, optional): A constant scaling factor to adjust rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor
        # Total number of input features should be 8 per qubit (4 direct + 4 interleaved)
        self.total_features: int = 8 * n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for Hybrid Direct-Interleaved Encoding with Augmented Local and Global Entanglement.

        For each qubit i:
          1. Direct encoding (first half of features):
             - Apply 4 rotation gates using features [4*i, 4*i+1, 4*i+2, 4*i+3].
             - The rotation gates follow the cyclic order: Rx, Ry, Rz, Rx.
          2. Interleaved encoding (second half of features):
             - Apply 4 rotation gates using features [40 + i + 10*j] for j in 0,...,3.
             - The rotation gates follow the cyclic order starting from the 5th rotation in the sequence: Ry, Rz, Rx, Ry.
          3. Local entanglement: Apply a ring of CNOT gates connecting adjacent qubits.
          4. Global entanglement: Apply CZ gates between every pair of qubits (complete graph).

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")

        # Define a helper function that applies a rotation based on the provided rotation index.
        # The rotation index determines which axis to use:
        #   - If index mod 3 == 1: use RX
        #   - If index mod 3 == 2: use RY
        #   - If index mod 3 == 0: use RZ
        def apply_rotation(angle: float, rotation_index: int, wire: int) -> None:
            if rotation_index % 3 == 1:
                qml.RX(phi=angle, wires=[wire])
            elif rotation_index % 3 == 2:
                qml.RY(phi=angle, wires=[wire])
            else:  # rotation_index % 3 == 0
                qml.RZ(phi=angle, wires=[wire])

        # Loop over each qubit and apply the hybrid encoding
        for qubit in range(self.n_qubits):
            # First half: Direct encoding with 4 contiguous features
            for j in range(4):
                feature_index = 4 * qubit + j
                angle = self.scaling_factor * np.pi * x[feature_index]
                rotation_index = j + 1  # j from 0 to 3 corresponds to rotation indices 1, 2, 3, 4
                apply_rotation(angle, rotation_index, qubit)

            # Second half: Interleaved encoding with 4 features in a round-robin style
            for j in range(4):
                feature_index = 40 + qubit + 10 * j
                angle = self.scaling_factor * np.pi * x[feature_index]
                rotation_index = j + 5  # j from 0 to 3 corresponds to rotation indices 5, 6, 7, 8
                apply_rotation(angle, rotation_index, qubit)

        # Local entanglement: create a ring of CNOT gates connecting adjacent qubits
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])

        # Global entanglement: apply CZ gates in a complete graph topology
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
