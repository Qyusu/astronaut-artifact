import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Calibrated Hierarchical Pauli Encoding with Simplified Global Entanglement feature map.

    This feature map implements a hierarchical encoding strategy for an 80-dimensional input vector.
    The input is partitioned into 4 equal blocks (each of 20 features) and each block is further
    divided into two mini-blocks of 10 features. In each mini-block, a cyclic sequence of Pauli
    rotations (chosen from RX, RY, and RZ) is applied to the qubits with rotation angles computed as
    alpha * π * x, where alpha is a pre-calibrated scaling factor. After the first mini-block of each
    block, a simplified local entanglement layer (realized as a nearest-neighbor CZ chain) is applied.
    Following the second mini-block, a final global entanglement layer (complete all-to-all CZ entanglement)
    consolidates the encoded information across all qubits.

    The overall circuit structure is as follows:

      For each block l = 0,1,2,3 (corresponding to 20 features per block):
        1. Mini-block 1 (first 10 features):
           For each qubit i (from 0 to n_qubits-1), apply a Pauli rotation gate.
           The gate is chosen cyclically from [RX, RY, RZ] using index (i + l) mod 3 and the angle is alpha * π * x[20*l + i].

        2. Local Entanglement Layer:
           Apply a nearest-neighbor CZ chain over the qubits (from qubit 0 to qubit n_qubits-2).

        3. Mini-block 2 (next 10 features):
           For each qubit i, apply a Pauli rotation (cyclically chosen as before) with angle alpha * π * x[20*l + 10 + i].

      After processing all 4 blocks, a final global entanglement layer is applied that connects every pair of qubits via CZ gates.

    Note:
      - The input feature vector x must have 80 features.
      - This implementation is independent of the number of qubits, though it is executed on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0) -> None:
        """Initialize the Calibrated Hierarchical Pauli Encoding feature map.

        Args:
            n_qubits (int): Number of qubits in the system. For a standard 80-dimensional input, n_qubits should be 10.
            alpha (float, optional): Pre-calibrated scaling factor used to compute rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Calibrated Hierarchical Pauli Encoding with Simplified Global Entanglement.

        The 80-dimensional input is divided into 4 blocks of 20 features each. Each block is further split into two
        mini-blocks (of 10 features each). For each mini-block, a cyclic sequence of Pauli rotations (RX, RY, RZ) is
        applied on the qubits with an angle of (alpha * π * feature_value). Between the two mini-blocks of each block,
        a local entangling layer (nearest-neighbor CZ chain) is inserted. Finally, a global entangling layer (complete
        all-to-all CZ connectivity) is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data dimension mismatch: expected {expected_features} features, got {x.shape[0]}.")

        # Define the cyclic sequence of Pauli rotations
        rotation_gates = [qml.RX, qml.RY, qml.RZ]

        block_size = 20       # Total features per block
        mini_block_size = 10  # Features per mini-block
        num_blocks = 4        # There are 4 blocks

        # Process each of the 4 blocks sequentially
        for l in range(num_blocks):
            base_idx = l * block_size
            
            # Mini-block 1: Encode first 10 features for this block
            for qubit in range(self.n_qubits):
                feature_idx = base_idx + qubit  # maps qubit i to feature index within the mini-block
                angle = self.alpha * np.pi * x[feature_idx]
                # Choose rotation gate cyclically; incorporate block index for variation
                gate = rotation_gates[(qubit + l) % 3]
                gate(phi=angle, wires=[qubit])
            
            # Local Entanglement Layer for the current block: Nearest-neighbor CZ chain
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            
            # Mini-block 2: Encode next 10 features for this block
            for qubit in range(self.n_qubits):
                feature_idx = base_idx + mini_block_size + qubit
                angle = self.alpha * np.pi * x[feature_idx]
                gate = rotation_gates[(qubit + l) % 3]
                gate(phi=angle, wires=[qubit])

        # Final Global Entanglement Layer: Complete graph of CZ entanglement across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map construction
