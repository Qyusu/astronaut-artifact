import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Non-overlapping Two-Rotation Alternating CNOT Map feature map.

    This feature map divides the 80-dimensional input into eight non-overlapping blocks of 10 features each.
    In every layer of the 10-qubit circuit, each qubit undergoes two fixed rotations:
      - First, an R_Z rotation
      - Then, an R_X rotation
    with the rotation angles computed as π times the corresponding feature value.
    Following the rotations, an alternating entanglement scheme is implemented:
      - In odd layers (layers 1, 3, 5, 7), CNOT gates are applied on qubit pairs: (0,1), (2,3), (4,5), (6,7), and (8,9).
      - In even layers (layers 2, 4, 6, 8), the pairing shifts to: (1,2), (3,4), (5,6), (7,8), and (9,0).
    This structure ensures efficient and unique feature encoding while establishing inter-qubit correlations for kernel-based classification.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Non-overlapping Two-Rotation Alternating CNOT Map feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of the qubit count, 
                            the circuit is intended to run on a 10-qubit simulator.
            n_layers (int, optional): Number of layers (blocks) in the circuit. Defaults to 8.
            rotation_multiplier (float, optional): Multiplier for the rotation angles, calculated as π * feature_value. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Non-overlapping Two-Rotation Alternating CNOT Map feature map.

        The 80-dimensional input is divided into eight non-overlapping blocks of 10 features each.
        In each layer:
          - Each qubit receives a feature and undergoes two rotations: first R_Z then R_X, 
            with the rotation angle set to rotation_multiplier multiplied by the feature value.
          - An entanglement block is applied:
                * For odd layers (1, 3, 5, 7): apply CNOT between (0,1), (2,3), (4,5), (6,7), and (8,9).
                * For even layers (2, 4, 6, 8): apply CNOT between (1,2), (3,4), (5,6), (7,8), and (9,0).

        Args:
            x (np.ndarray): Input data array with shape (80,), with values between 0.0 and 1.0.
        """
        
        # Ensure the input vector has 80 features
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")
            
        # Process each layer
        for l in range(self.n_layers):
            # Each layer uses a non-overlapping block of 10 features
            start = 10 * l
            end = 10 * (l + 1)
            block = x[start:end]
            
            # Apply rotations on each of the 10 qubits in the current layer
            for j in range(self.n_qubits):
                angle = self.rotation_multiplier * block[j]
                qml.RZ(phi=angle, wires=j)
                qml.RX(phi=angle, wires=j)
            
            # Determine the entanglement pattern based on the layer index (1-indexed)
            if (l + 1) % 2 == 1:
                # Odd layer: CNOT pairs (0,1), (2,3), (4,5), (6,7), (8,9)
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[2, 3])
                qml.CNOT(wires=[4, 5])
                qml.CNOT(wires=[6, 7])
                qml.CNOT(wires=[8, 9])
            else:
                # Even layer: CNOT pairs (1,2), (3,4), (5,6), (7,8), (9,0)
                qml.CNOT(wires=[1, 2])
                qml.CNOT(wires=[3, 4])
                qml.CNOT(wires=[5, 6])
                qml.CNOT(wires=[7, 8])
                qml.CNOT(wires=[9, 0])
