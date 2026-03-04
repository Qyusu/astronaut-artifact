import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Layered Block Feature Map with Dual Rotations.

    This feature map divides the 80 PCA-reduced features into 4 blocks of 20 features each.
    Each block is mapped onto 2 consecutive layers on a 10-qubit circuit:
      - The first 10 features in the block drive RY rotations on qubits 0 to 9 (angle = π * x_{{20b+i}}).
      - The next 10 features drive RX rotations on the same qubits (angle = π * x_{{20b+10+i}}).
    After the dual rotation layers, a local cyclic entanglement is applied via CZ gates connecting each qubit
    to its neighbor, forming a ring. At the end of each block, an intermediate global entanglement step
    couples a designated representative qubit (chosen as wire b for block b) with the representative of the
    previous block using a controlled-phase gate. Finally, a final global entanglement operator is applied
    to complete the cycle among all block representatives.

    Note: Although the design is conceptually independent of the number of qubits, this implementation is
    intended to run on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the Dual-Layered Block Feature Map with Dual Rotations.

        Args:
            n_qubits (int): Number of qubits (for this design, use 10).
            cp_phase (float, optional): Fixed controlled-phase angle for global entanglement. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_blocks: int = 4          # 4 blocks in total
        self.features_per_block: int = 20  # Each block uses 20 features (10 for RY and 10 for RX)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dual-Layered Block Feature Map with Dual Rotations.

        The 80-dimensional input vector is divided into 4 blocks. For each block b (b = 0, 1, 2, 3):
          1. Apply RY rotations on all 10 qubits using the first 10 features of the block.
          2. Apply RX rotations on all 10 qubits using the next 10 features of the block.
          3. Implement local cyclic entanglement by applying CZ gates between neighboring qubits in a ring.
          4. Perform an intermediate global entanglement by coupling the representative qubit (wire b)
             with the representative from the previous block (wire b-1), for b > 0.
        Finally, a concluding global entanglement stage couples the representative of the first block (wire 0)
        with that of the last block (wire 3) to complete a cyclic entanglement among the blocks.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Loop over each of the 4 blocks
        for block in range(self.n_blocks):
            block_start: int = block * self.features_per_block
            
            # First rotation layer: apply RY rotations using the first 10 features of the block
            for i in range(10):
                angle: float = np.pi * x[block_start + i]
                qml.RY(phi=angle, wires=[i])
            
            # Second rotation layer: apply RX rotations using the next 10 features of the block
            for i in range(10):
                angle: float = np.pi * x[block_start + 10 + i]
                qml.RX(phi=angle, wires=[i])
            
            # Local cyclic entanglement: apply CZ gates in a ring across all 10 qubits
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])
            
            # Intermediate global entanglement: couple representative qubits in a cyclic manner
            # We choose the representative qubit for block 'block' to be wire 'block'
            if block > 0:
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[block, block - 1])
        
        # Final global entanglement: complete the cycle among block representatives
        # Representatives from blocks are on wires 0, 1, 2, and 3
        qml.ControlledPhaseShift(phi=self.cp_phase, wires=[0, self.n_blocks - 1])
