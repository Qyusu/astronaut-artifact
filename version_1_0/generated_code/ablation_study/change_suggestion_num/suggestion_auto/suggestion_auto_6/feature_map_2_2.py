import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class implementing the Enhanced Triple-Rotation with Extended Alternating Entanglement.

    This feature map divides the 80-dimensional input into 8 non-overlapping groups of 10 features, each feeding a distinct circuit layer.
    In each layer, every qubit undergoes a deterministic triple-rotation sequence:
      - First, an R_Z gate
      - Then, an R_Y gate
      - Finally, an R_X gate
    with each rotation angle calculated as π times its assigned feature value. 
    After the rotations, an alternating entanglement block is applied:
      - Odd layers (layers 1, 3, 5, 7) adopt a conventional pairwise CNOT arrangement on qubits:
            (0,1), (2,3), (4,5), (6,7), (8,9)
            along with additional fixed entangling operations: a cross-link via a CNOT between qubits 0 and 9
            and a controlled-phase gate (CP) between qubits 3 and 8.
      - Even layers (layers 2, 4, 6, 8) use a shifted pairing configuration with CNOTs on:
            (1,2), (3,4), (5,6), (7,8) and a wrap-around pair (9,0)
            plus an additional controlled-phase gate between qubits 2 and 7.
    This design captures higher-order correlations and enhances the expressivity of the quantum kernel for QSVM applications.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, cp_angle: float = np.pi/4, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Enhanced Triple-Rotation with Extended Alternating Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The circuit is designed for 10 qubits (n_qubits=10).
            n_layers (int, optional): Number of layers in the circuit. Default is 8.
            cp_angle (float, optional): Fixed phase angle for controlled-phase gates. Default is π/4.
            rotation_multiplier (float, optional): Multiplier for input features to set rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.cp_angle: float = cp_angle
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Triple-Rotation with Extended Alternating Entanglement feature map.

        The 80-dimensional input is divided into 8 non-overlapping groups of 10 features, each group assigned to a distinct layer.
        In every layer, each qubit j (from 0 to 9) receives its feature from x[10*l + j] and undergoes three successive rotations:
          R_Z, then R_Y, then R_X, with the rotation angle set to rotation_multiplier * feature_value.
        Following the rotations, an entanglement block is applied that alternates based on the layer:
          - For odd layers (layer number 1, 3, 5, 7):
              * Conventional pairwise CNOTs: (0,1), (2,3), (4,5), (6,7), (8,9)
              * Additional entangling operations: a cross-link CNOT (0,9) and a ControlledPhaseShift gate between qubits 3 and 8.
          - For even layers (layer number 2, 4, 6, 8):
              * Shifted pairing CNOTs: (1,2), (3,4), (5,6), (7,8) and a wrap-around pair (9,0)
              * An additional ControlledPhaseShift gate between qubits 2 and 7.

        Args:
            x (np.ndarray): Input data array with shape (80,), with values in [0.0, 1.0].
        """
        
        # Loop over each layer (8 layers for an 80-dimensional input with 10 features per layer)
        for l in range(self.n_layers):
            # Extract 10 features for the current layer (non-overlapping groups)
            group_features = x[10 * l : 10 * (l + 1)]
            
            # Apply triple rotations to each of the 10 qubits in the current layer
            for j in range(self.n_qubits):
                angle = self.rotation_multiplier * group_features[j]
                qml.RZ(phi=angle, wires=j)
                qml.RY(phi=angle, wires=j)
                qml.RX(phi=angle, wires=j)
            
            # Use 1-indexed layer numbering for alternating entanglement patterns
            current_layer = l + 1
            
            if current_layer % 2 == 1:
                # Odd layers: Conventional pairwise CNOT arrangement
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[2, 3])
                qml.CNOT(wires=[4, 5])
                qml.CNOT(wires=[6, 7])
                qml.CNOT(wires=[8, 9])
                
                # Additional fixed entangling operations for odd layers
                qml.CNOT(wires=[0, 9])  # Cross-link connecting the first and last qubits
                qml.ControlledPhaseShift(phi=self.cp_angle, wires=[3, 8])  # CP gate to capture higher-order correlations
            else:
                # Even layers: Shifted pairing configuration
                qml.CNOT(wires=[1, 2])
                qml.CNOT(wires=[3, 4])
                qml.CNOT(wires=[5, 6])
                qml.CNOT(wires=[7, 8])
                qml.CNOT(wires=[9, 0])  # Wrap-around pair to complete the shifted pattern
                
                # Additional fixed entangling operations for even layers
                qml.ControlledPhaseShift(phi=self.cp_angle, wires=[2, 7])  # CP gate for extended entanglement
