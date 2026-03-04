import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# You can add additional imports here if necessary


class LayeredLinearRotationFeatureMap(BaseFeatureMap):
    """Layered Linear Rotation with All-to-All Entanglement feature map.
    
    This feature map embeds an 80-dimensional input into a quantum circuit using a layered structure.
    The normalized 80-dimensional input is divided into 'layers' sequential groups, each of size 'n_qubits'.
    For each layer, every qubit undergoes two rotations, RZ and RX, with angles given by π times the corresponding feature value.
    This is followed by an entanglement stage using an alternating pattern:
      - For odd layers (1-indexed odd, i.e. layer index 0, 2, ...), CNOT gates are applied between qubit pairs (0,1), (2,3), etc.
      - For even layers (1-indexed even, i.e. layer index 1, 3, ...), CNOT gates are applied between qubit pairs (1,2), (3,4), etc., with an additional wrap-around connection from the last qubit to the first if applicable.
    
    Note: Although the design is modular and does not inherently depend on the number of qubits,
    this implementation assumes the input length equals n_qubits * layers (default 10 * 8 = 80),
    which is the case for the intended 10-qubit simulator.
    
    Hyperparameters:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        layers (int): Number of layers in the circuit. Default is 8, corresponding to 80 input features.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8) -> None:
        """Initialize the Layered Linear Rotation feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers in the circuit. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The 80-dimensional input is divided into 'layers' groups, with each group corresponding to a layer.
        In each layer, every qubit is rotated using RZ and RX with an angle π * feature_value.
        An entanglement step is then applied in an alternating pattern across layers to induce all-to-all correlations.
        
        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,). Expected shape is (80,) for the default configuration.
        """
        # Check that the input has the expected dimension
        expected_dim = self.n_qubits * self.layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension must be {expected_dim} (got {x.shape[0]})")

        # Process each layer
        for layer in range(self.layers):
            base_idx = layer * self.n_qubits
            # Perform single-qubit rotations based on the corresponding features
            for qubit in range(self.n_qubits):
                angle = np.pi * x[base_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply entanglement based on alternating layer pattern
            if layer % 2 == 0:
                # For odd-numbered layers (1-indexed odd): connect pairs (0,1), (2,3), ...
                for i in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[i, i + 1])
            else:
                # For even-numbered layers (1-indexed even): connect pairs (1,2), (3,4), ...
                for i in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[i, i + 1])
                # Additionally, if the last qubit index is odd, add a wrap-around CNOT from the last qubit to the first
                if (self.n_qubits - 1) % 2 == 1:
                    qml.CNOT(wires=[self.n_qubits - 1, 0])
