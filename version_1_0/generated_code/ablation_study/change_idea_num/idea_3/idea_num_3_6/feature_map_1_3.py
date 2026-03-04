import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedBlockEncodingFeatureMap(BaseFeatureMap):
    """Interleaved Block Encoding with Modular Rotations feature map.

    This feature map organizes the 80-dimensional input into 8 blocks, each corresponding to a layer in which 10
    features (one per qubit) are used to drive single-qubit rotations. For block l (l = 0,...,7), the rotation
    applied on qubit j is chosen as follows:
      - If l is even, apply RZ with rotation angle = scaling_factor * x[10*l + j].
      - If l is odd, apply RY with rotation angle = scaling_factor * x[10*l + j].
    After the rotations in each block, an entanglement layer is applied using controlled-Z (CZ) gates with a
    modular connectivity pattern, connecting qubit j with qubit (j+2) mod n_qubits. This structure enables
    intricate correlations between qubits while encoding the input features linearly.

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        scaling_factor (float): Factor to scale the input features for rotation angles (default: π).
        num_blocks (int): Number of blocks or layers (default: 8, so that 8×10 = 80 features are used).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_blocks: int = 8) -> None:
        """Initialize the Interleaved Block Encoding Feature Map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            scaling_factor (float): Scaling factor for rotation angles (default: π).
            num_blocks (int): Number of blocks/layers (default: 8, corresponding to 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_blocks = num_blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved Block Encoding Feature Map.

        The input feature vector is assumed to have at least num_blocks * n_qubits features (typically 80).
        It is partitioned into blocks such that for block l and qubit j, the feature x[10*l + j] is used to determine
        the rotation angle. If l is even, an RZ gate is applied; if l is odd, an RY gate is applied. After the rotations
        of a block, an entanglement layer is applied using CZ gates connecting each qubit j to qubit (j+2) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of dimension at least num_blocks * n_qubits.
        """
        required_length = self.num_blocks * self.n_qubits
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        for block in range(self.num_blocks):
            # Apply single-qubit rotations based on the block's parity
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                angle = self.scaling_factor * x[feature_index]
                if block % 2 == 0:
                    # Even block: apply RZ rotation
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # Odd block: apply RY rotation
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply the entanglement layer using a modular CZ connectivity: connect qubit j with qubit (j+2) mod n_qubits
            for qubit in range(self.n_qubits):
                target = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, target])
