import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedModularBlockFeatureMap(BaseFeatureMap):
    """Enhanced Modular Block Encoding with Star-Pattern Entanglement feature map.

    This feature map encodes an 80-dimensional input vector by dividing it into 10 blocks of 8 features each.
    Each block is directly encoded on an individual qubit through a predetermined sequence of rotations (RZ and RX),
    where the rotation angle is given by π times the normalized feature value. In particular, for each block of 8 features,
    the rotations are applied in the following order on the corresponding qubit:
        - For odd-indexed features (1, 3, 5, 7) use RZ.
        - For even-indexed features (2, 4, 6, 8) use RX.

    After encoding, a two-stage entanglement strategy is applied:
      1. A cyclic (ring) arrangement of CNOT gates between neighboring qubits to propagate local correlations.
      2. A star-pattern entanglement where a designated hub qubit (default is qubit 5) is entangled via CZ gates
         with all other qubits, integrating global feature interactions.

    Note:
      - For an 80-feature input, the circuit expects n_qubits to be 10 (i.e., 10 blocks of 8 features each).
      - The design is modular and can be generalized, but the input length must match n_qubits * 8.

    Hyperparameters:
        n_qubits (int): Number of qubits in the circuit, also determining the number of feature blocks.
        hub_qubit (int): The central hub qubit for star-pattern entanglement. Defaults to 5.
    """

    def __init__(self, n_qubits: int, hub_qubit: int = 5) -> None:
        """Initialize the Enhanced Modular Block Encoding with Star-Pattern Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-feature input, n_qubits should be 10.
            hub_qubit (int, optional): Central hub qubit for star-pattern entanglement. Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.hub_qubit: int = hub_qubit
        # Ensure the hub qubit index is within range
        if self.hub_qubit < 0 or self.hub_qubit >= self.n_qubits:
            self.hub_qubit = self.n_qubits // 2  # Default to the middle qubit if the provided hub is invalid

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Modular Block Encoding with Star-Pattern Entanglement feature map.

        The 80-dimensional input is divided into 10 blocks (one per qubit) of 8 features each. For each block i, the 8
        features are encoded on qubit i by applying a sequence of rotations. The rotation applied depends on the feature
        index in the block: RZ is used for odd-indexed features and RX for even-indexed ones (using 1-indexing).
        Each rotation angle is given by π multiplied by the corresponding feature value. 

        After the encoding stage, two entanglement layers are applied:
          1. A cyclic entanglement layer using CNOT gates arranged in a ring topology, where each qubit
             controls the next in sequence.
          2. A star-pattern entanglement layer using CZ gates, where a designated hub qubit (default 5) is
             entangled with every other qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits*8,). For n_qubits=10, x should have shape (80,).
        """
        block_size: int = 8  # Each qubit encodes 8 features

        # ----------- Encoding Stage: RZ and RX Rotations ------------
        for i in range(self.n_qubits):
            block_start: int = i * block_size
            for j in range(block_size):
                feature_index: int = block_start + j
                angle: float = np.pi * x[feature_index]
                # Use 1-indexing: odd-indexed feature => RZ, even-indexed feature => RX
                if ((j + 1) % 2) == 1:
                    qml.RZ(phi=angle, wires=[i])
                else:
                    qml.RX(phi=angle, wires=[i])

        # -------------- First Stage Entanglement: Cyclic (Ring) CNOTs ----------------
        for i in range(self.n_qubits):
            target: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, target])

        # -------------- Second Stage Entanglement: Star-Pattern CZ ----------------
        for i in range(self.n_qubits):
            if i != self.hub_qubit:
                qml.CZ(wires=[self.hub_qubit, i])
