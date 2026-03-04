import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Piecewise Hierarchical Pauli Encoding with Mini-block Adaptive Scaling Feature Map.

    This feature map encodes an 80-dimensional (or, more generally, 8*n_qubits-dimensional) input vector that has been reduced using PCA.
    The input is partitioned into four equal subsets (blocks) with each block consisting of 20 features. Each block is further divided into two
    consecutive mini-blocks of 10 features each. In each mini-block, every qubit is driven by a cyclic sequence of Pauli rotations
    (cycling through RX, RY, and RZ) with rotation angles given by α·π·x, where α differs between the two mini-blocks.

    For each block l (l = 0,1,2,3):
      - The first mini-block (E^(1)_l) applies, for qubit j (j = 0,...,n_qubits-1), a rotation gate chosen from the cycle [RX, RY, RZ]
        with angle = alpha1 * π * x[20*l + j].
      - A local entanglement layer is then applied via a nearest-neighbor CZ chain (across qubits 0 to n_qubits-1).
      - The second mini-block (E^(2)_l) applies, for qubit j, a rotation with angle = alpha2 * π * x[20*l + n_qubits + j] using the same cyclic
        ordering of rotation gates.

    After processing all four blocks, a final global entanglement layer is applied using a complete graph of CZ gates to integrate the quantum state
    across all qubits.

    Note:
      - The input feature vector x is expected to have a length equal to 8 * n_qubits. For a 10-qubit simulator, this yields 80 features.
    """
    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0) -> None:
        """Initialize the Piecewise Hierarchical Pauli Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. The expected input feature vector length is 8 * n_qubits.
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Piecewise Hierarchical Pauli Encoding with Mini-block Adaptive Scaling.

        The 8*n_qubits-dimensional input (e.g., 80 for n_qubits=10) is split into four blocks of 2*n_qubits features each.
        Each block is subdivided into two mini-blocks of n_qubits features. For each mini-block, qubits are driven by a cyclic sequence
        of Pauli rotations (RX, RY, RZ) with rotation angles computed as alpha * π * x_i (with alpha1 for the first mini-block and
        alpha2 for the second mini-block). A local entanglement layer (nearest-neighbor CZ chain) is applied between the two mini-blocks
        of each block, followed by a final global entanglement layer (complete graph of CZ gates) across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,). For example, for a 10-qubit system, the shape should be (80,).
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {x.shape[0]}")

        # Define the cyclic sequence of Pauli rotation gates: RX, RY, RZ
        rotation_gates = [qml.RX, qml.RY, qml.RZ]

        # There are 4 blocks. Each block uses 2 * n_qubits features (first n_qubits for mini-block 1, second n_qubits for mini-block 2)
        for block in range(4):
            block_start = block * 2 * self.n_qubits
            
            # Mini-block 1 encoding: use scaling factor alpha1
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha1 * np.pi * x[feature_index]
                # Choose the rotation gate cyclically based on the qubit index
                rotation_gate = rotation_gates[qubit % len(rotation_gates)]
                rotation_gate(angle, wires=qubit)
            
            # Local entanglement layer: Nearest-neighbor CZ chain (open chain)
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
            
            # Mini-block 2 encoding: use scaling factor alpha2
            for qubit in range(self.n_qubits):
                feature_index = block_start + self.n_qubits + qubit
                angle = self.alpha2 * np.pi * x[feature_index]
                # Use the same cyclic sequence for rotation gates
                rotation_gate = rotation_gates[qubit % len(rotation_gates)]
                rotation_gate(angle, wires=qubit)

        # Final Global Entanglement Layer: Apply a complete graph of CZ gates across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map construction