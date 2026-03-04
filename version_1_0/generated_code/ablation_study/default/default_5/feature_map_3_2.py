import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ExtendedDualAxisGlobalCPEntanglementMap(BaseFeatureMap):
    """Extended Dual-Axis Global CP Entanglement Map feature map.

    This feature map divides the 80 PCA-reduced features into 4 blocks (layers) of 20 features each, with each block
    embedded onto a 10-qubit register. For each block (indexed by l from 0 to 3), every qubit i (i = 1,...,10) undergoes:
      - An RZ rotation with an angle of 2π multiplied by the feature at index 20*l + i (using 1-indexed notation).
      - An RX rotation with an angle of 2π multiplied by the feature at index 20*l + 10 + i.
    In the code below, 0-indexing is used, so for each qubit index i (0 to 9):
      - RZ rotation uses feature at index (20*l + i).
      - RX rotation uses feature at index (20*l + 10 + i).

    After the rotations for each block, an intra-block entanglement stage is applied:
      1. An all-to-all controlled-phase (CP) entanglement network couples every pair of qubits within the block.
      2. A cross-group entanglement stage partitions the qubits into two groups (qubits 0–4 and 5–9) and applies CZ gates
         between every qubit in the first group and every qubit in the second.

    Finally, a global all-to-all CP entanglement layer is applied across all qubits, ensuring comprehensive mixing of quantum
    information and capturing high-order correlations.

    Note:
      - The input features are expected to be normalized (typically in the [0,1] range) to handle rotation periodicity.
      - This feature map is non-trainable and encodes the classical data in a fixed, linear manner.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4, rotation_multiplier: float = 2 * np.pi, cp_phase: float = np.pi / 4) -> None:
        """Initialize the Extended Dual-Axis Global CP Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of blocks/layers. Each block encodes 20 features. Defaults to 4 (total 80 features).
            rotation_multiplier (float, optional): Multiplier for rotation angles for both RZ and RX rotations. Defaults to 2π.
            cp_phase (float, optional): Fixed phase angle for Controlled-Phase (CP) gates. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Extended Dual-Axis Global CP Entanglement Map.
        
        The input x is expected to be a one-dimensional numpy array of length (layers * 20), typically 80 elements.
        For each block (layer) l (l = 0, 1, 2, 3):
          - For each qubit i (0 to 9):
              * Apply an RZ rotation with angle = 2π * x[20*l + i].
              * Apply an RX rotation with angle = 2π * x[20*l + 10 + i].
          - Apply intra-block entanglement:
              * All-to-all CP entanglement: Apply ControlledPhaseShift between every pair of qubits within the block.
              * Cross-group CZ entanglement: Partition the qubits into two groups (qubits 0-4 and 5-9) and apply CZ between all pairs across groups.
        After processing all blocks, a final global all-to-all CP entanglement layer is applied across the 10 qubits.
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * 20) (typically 80 elements).
        """
        expected_length = self.layers * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        # Process each block/layer
        for l in range(self.layers):
            # Apply dual-axis rotations on each qubit in the block
            for qubit in range(self.n_qubits):
                # RZ rotation: using feature at index (20*l + qubit)
                rz_index = l * 20 + qubit
                rz_angle = self.rotation_multiplier * x[rz_index]
                qml.RZ(phi=rz_angle, wires=[qubit])
                
                # RX rotation: using feature at index (20*l + 10 + qubit)
                rx_index = l * 20 + self.n_qubits + qubit  
                rx_angle = self.rotation_multiplier * x[rx_index]
                qml.RX(phi=rx_angle, wires=[qubit])
            
            # Intra-block entanglement: All-to-all CP entanglement within the block
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
            
            # Cross-group entanglement within the block: partition qubits into two groups (0-4 and 5-9)
            half = self.n_qubits // 2
            for i in range(half):
                for j in range(half, self.n_qubits):
                    qml.CZ(wires=[i, j])
        
        # Final global all-to-all CP entanglement across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
