import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Triple-Layer Block Entanglement Feature Map V3
# This feature map segments the 80-dimensional input data into blocks that are mapped onto individual qubits.
# For each block, three sequential rotational layers are applied:
#   Layer 1: Rotations with RZ for odd-indexed features (1-indexed) and RY for even-indexed features.
#   Layer 2: Rotations with RX for odd-indexed features and RZ for even-indexed features.
#   Layer 3: Rotations with RY for odd-indexed features and RX for even-indexed features.
# Each rotation uses an angle computed as theta = scale * x_feature, with scale typically set to π.
# After the block encoding, a local entanglement layer is applied via pairwise CNOT gates between adjacent qubits in a ring topology.
# This is followed by a global entanglement layer where each qubit is entangled with the qubit offset by 5 (modulo the number of qubits).


class SeedFeatureMap(BaseFeatureMap):
    """Triple-Layer Block Entanglement Feature Map V3.

    The 80-dimensional input data is segmented into blocks, one per qubit. For each block, three sequential rotation layers 
    are applied:
      - Layer 1: For each feature in the block, apply RZ if the feature's index (1-indexed) is odd, or RY if even.
      - Layer 2: For each feature, apply RX if odd (1-indexed), or RZ if even.
      - Layer 3: For each feature, apply RY if odd (1-indexed), or RX if even.
    Each rotation angle is given by θ = π * x_feature. 
    After encoding, a local entanglement is created via CNOT gates between adjacent qubits (in a ring),
    and a global entanglement is added by applying CNOT gates between each qubit and the qubit (q + 5) modulo the total number of qubits.

    Note: The number of qubits must evenly divide 80. For example, with 10 qubits, each qubit encodes 8 features.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Triple-Layer Block Entanglement Feature Map V3.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.
            scale (float, optional): Scaling factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits {self.n_qubits} does not evenly divide 80.")
        self.block_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Triple-Layer Block Entanglement Feature Map V3.

        The circuit segments the 80-dimensional input into blocks (one per qubit), applies three sequential rotation layers
        per block, followed by local and global entanglement layers based on CNOT gates.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data x must be of dimension 80.")

        # Block Encoding: For each qubit (block), apply three sequential rotation layers
        for q in range(self.n_qubits):
            start_index = q * self.block_size
            end_index = (q + 1) * self.block_size
            block_features = x[start_index:end_index]

            # Layer 1: Use RZ for odd-indexed features and RY for even-indexed features (1-indexed)
            for k in range(self.block_size):
                angle = self.scale * block_features[k]
                if (k + 1) % 2 == 1:  # odd-indexed
                    qml.RZ(phi=angle, wires=[q])
                else:  # even-indexed
                    qml.RY(phi=angle, wires=[q])

            # Layer 2: Use RX for odd-indexed features and RZ for even-indexed features (1-indexed)
            for k in range(self.block_size):
                angle = self.scale * block_features[k]
                if (k + 1) % 2 == 1:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RZ(phi=angle, wires=[q])

            # Layer 3: Use RY for odd-indexed features and RX for even-indexed features (1-indexed)
            for k in range(self.block_size):
                angle = self.scale * block_features[k]
                if (k + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=[q])
                else:
                    qml.RX(phi=angle, wires=[q])

        # Local Entanglement: Apply CNOT gates between adjacent qubits in a ring
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Global Entanglement: Apply CNOT gates between each qubit and the qubit (q + 5) mod n_qubits
        for q in range(self.n_qubits):
            target = (q + 5) % self.n_qubits
            qml.CNOT(wires=[q, target])
