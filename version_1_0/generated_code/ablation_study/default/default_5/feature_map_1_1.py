import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayeredRYZZFeatureMap(BaseFeatureMap):
    """Layered RY-ZZ Feature Map class.

    This feature map is constructed by dividing an 80-dimensional input into 8 groups 
    of 10 features each. For each layer l (0 ≤ l ≤ 7), every qubit i (i = 1,...,10) 
    undergoes an RY rotation with an angle given by π multiplied by the corresponding normalized feature x[10*l + i].
    Following the local rotations, a cyclic set of controlled-Z (CZ) gates is applied by connecting 
    qubit i with qubit (i+1 mod 10) to form a ring topology. 
    
    This structure encodes each feature individually and enforces a balanced entanglement across qubits,
    which has been suggested to enhance data separability in quantum kernel designs.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 8, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Layered RY-ZZ feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Defaults to 8.
            rotation_multiplier (float, optional): Multiplier for input features to scale the rotation angle. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the layered RY-ZZ feature map.
        
        The 80-dimensional input is divided into 8 groups of 10 features each. For every layer, 
        each qubit undergoes an RY rotation with an angle π*x, followed by a ring of CZ gates that 
        entangle the qubits in a cyclic fashion.
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature array must have length {expected_length}, got {len(x)}.")

        # Loop over each layer
        for layer in range(self.layers):
            # Local RY rotations for each qubit using corresponding feature
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = self.rotation_multiplier * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply entangling layer using cyclic Controlled-Z (CZ) gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
