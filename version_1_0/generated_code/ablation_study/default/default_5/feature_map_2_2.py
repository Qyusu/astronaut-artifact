import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridDualAxisWithCrossGroupEntanglementMap(BaseFeatureMap):
    """Hybrid Dual-Axis with Cross-Group Entanglement Map feature map.

    This feature map divides the 80 PCA-reduced features into 4 sequential blocks (layers) of 20 features each.
    For each block, every qubit is encoded by a pair of rotations:
      - An RZ rotation with an angle equal to 2π times one feature (from the first 10 features of the block).
      - An RX rotation with an angle equal to 2π times a different feature (from the last 10 features of the block).
    After the rotations, an all-to-all controlled-phase (CP) entanglement layer is applied among all qubits,
    followed by a cross-group entanglement layer that partitions the qubits into two groups of 5 and applies CZ gates
    between every qubit in the first group and every qubit in the second group.
    This design maintains a non-trainable, linear encoding while ensuring robust intra- and inter-group correlations.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4, rotation_multiplier: float = 2 * np.pi, cp_phase: float = np.pi / 4) -> None:
        """Initialize the Hybrid Dual-Axis with Cross-Group Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of blocks (each block encodes 20 features). Defaults to 4.
                                      The total input dimension is layers * 20 (typically 80).
            rotation_multiplier (float, optional): Multiplier for the rotation angles (applied to both RZ and RX rotations).
                                                   Defaults to 2π.
            cp_phase (float, optional): Phase angle used in the controlled-phase (CP) gates for all-to-all entanglement.
                                        Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hybrid Dual-Axis with Cross-Group Entanglement Map.
        
        The input data x is expected to be an 80-dimensional array (for 4 layers × 20 features per layer).
        For each layer (block) l (0 ≤ l ≤ 3):
          - For each qubit i (0 ≤ i ≤ 9):
               * Apply an RZ rotation with angle = 2π * x[20*l + i].
               * Apply an RX rotation with angle = 2π * x[20*l + 10 + i].
          - Apply an all-to-all CP entanglement layer where every pair of qubits (i < j) is connected via a
            controlled-phase gate with a fixed phase (cp_phase).
          - Apply a cross-group entanglement layer by partitioning the qubit register into two groups (first 5 and last 5)
            and applying a CZ gate between every qubit in the first group and every qubit in the second group.
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * 20) (typically 80).
        """
        expected_length = self.layers * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        for block in range(self.layers):
            # Apply dual-axis rotations for each qubit in the block
            for qubit in range(self.n_qubits):
                # RZ rotation: use the first 10 features in the block
                rz_index = block * 20 + qubit
                rz_angle = self.rotation_multiplier * x[rz_index]
                qml.RZ(phi=rz_angle, wires=[qubit])
                
                # RX rotation: use the next 10 features in the block
                rx_index = block * 20 + self.n_qubits + qubit
                rx_angle = self.rotation_multiplier * x[rx_index]
                qml.RX(phi=rx_angle, wires=[qubit])
            
            # All-to-all controlled-phase (CP) entanglement layer across all qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
            
            # Cross-group entanglement layer: partition qubits into two groups and apply CZ gates
            half = self.n_qubits // 2
            for i in range(half):
                for j in range(half, self.n_qubits):
                    qml.CZ(wires=[i, j])
