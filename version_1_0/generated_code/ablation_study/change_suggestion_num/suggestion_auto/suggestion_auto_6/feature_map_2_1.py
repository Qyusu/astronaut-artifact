import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class implementing the Triple-Rotation Overlap Entangled Map.

    This feature map embeds an 80-dimensional input via a sliding window into a 10-qubit circuit over 8 layers.
    For each layer l (0 to 7) and each qubit j (0 to 9), the feature assigned is given by
    x[((l * window_stride + j) mod 80)] where window_stride is set to 5.
    Each qubit undergoes three successive rotations: R_Z, R_Y, and R_X with rotation angles equal to π times the selected feature value.
    Afterwards, an entanglement block is applied with an alternating pattern:
      - In odd-numbered layers, standard CNOT pairs (0,1), (2,3), (4,5), (6,7), (8,9) are applied along with additional long-range connections (0,5) and (4,9).
      - In even-numbered layers, a shifted pairing strategy is used with pairs (1,2), (3,4), (5,6), (7,8) and a supplementary cross connection (0,9).
    This design enables overlapping encoding of input features and enhanced entanglement, which can be beneficial for QSVM on NISQ devices.
    
    Args:
        BaseFeatureMap: Base feature map class from which this map is derived.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, window_stride: int = 5, rotation_multiplier: float = np.pi) -> None:
        """Initialize the SeedFeatureMap with provided hyperparameters.
        
        Args:
            n_qubits (int): Number of qubits. (The generated map will use 10 qubits.)
            n_layers (int, optional): The number of layers in the circuit. Default is 8.
            window_stride (int, optional): The stride used in the sliding window for feature assignment. Default is 5.
            rotation_multiplier (float, optional): The multiplier for the input feature to determine the rotation angle. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.window_stride: int = window_stride
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the Triple-Rotation Overlap Entangled Map feature map.
        
        For each layer l and qubit j, the feature x[((l*window_stride + j) mod 80)] is embedded via three successive rotations
        (R_Z, R_Y, and R_X) with angles set to π*x_value. An alternating entanglement block is then applied:
          - Odd layers: use standard pairs with additional long-range CNOTs, e.g., (0,1), (2,3), ..., plus (0,5) and (4,9).
          - Even layers: use a shifted pairing strategy, e.g., (1,2), (3,4), ..., plus an extra CNOT between qubits (0,9).
        
        Args:
            x (np.ndarray): Input data (80,) with values in [0.0, 1.0].
        """
        
        # Loop over each layer
        for l in range(self.n_layers):
            # Apply single qubit rotations on each qubit using a sliding window to pick features
            for j in range(self.n_qubits):
                feature_index: int = (l * self.window_stride + j) % 80
                feature_value: float = x[feature_index]
                
                # Apply three successive rotations with angles = π * feature_value
                qml.RZ(phi=self.rotation_multiplier * feature_value, wires=j)
                qml.RY(phi=self.rotation_multiplier * feature_value, wires=j)
                qml.RX(phi=self.rotation_multiplier * feature_value, wires=j)
            
            # Apply entanglement layer based on layer parity
            if l % 2 == 1:
                # Odd-numbered layers: standard pairings and additional long-range entanglements
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[2, 3])
                qml.CNOT(wires=[4, 5])
                qml.CNOT(wires=[6, 7])
                qml.CNOT(wires=[8, 9])
                # Additional long-range entanglements
                qml.CNOT(wires=[0, 5])
                qml.CNOT(wires=[4, 9])
            else:
                # Even-numbered layers: shifted pairing strategy with supplementary cross connection
                qml.CNOT(wires=[1, 2])
                qml.CNOT(wires=[3, 4])
                qml.CNOT(wires=[5, 6])
                qml.CNOT(wires=[7, 8])
                # Supplementary cross connection
                qml.CNOT(wires=[0, 9])
