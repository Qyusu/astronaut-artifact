import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class LayeredRotationalRingFeatureMap(BaseFeatureMap):
    """
    Layered Rotational Ring Feature Map.

    This feature map embeds an 80-dimensional input (assumed to be normalized in [0, 1]) into a quantum state
    on a quantum device by dividing the features into layers. Each layer applies single-qubit rotations 
    (RX for odd-numbered layers and RY for even-numbered layers) on each qubit with angle equal to 2π times the
    corresponding feature value. Immediately after each rotation layer, a ring-shaped entanglement is established
    by applying controlled-Z (CZ) gates between neighboring qubits (with periodic boundary conditions).

    The architecture is defined independently of a specific qubit count. By default, it is executed on a 10-qubit
    simulator, which results in 8 layers (since 80 features / 10 qubits = 8 layers).
    
    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
        n_layers (int, optional): Number of layers. If not provided, it is inferred as (80 / n_qubits) when 80
                                  is divisible by n_qubits; otherwise, it defaults to integer floor division.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Determine the number of layers based on the input feature dimension (80) if not provided
        if n_layers is None:
            if 80 % n_qubits == 0:
                self.n_layers = 80 // n_qubits
            else:
                # If 80 is not exactly divisible by n_qubits, use floor division
                self.n_layers = 80 // n_qubits
        else:
            self.n_layers = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Layered Rotational Ring Feature Map.
        
        The circuit is built in layers. For each layer:
          1. 10 features (one per qubit) parameterize a single-qubit rotation. Odd-numbered layers use RX,
             while even-numbered layers use RY. The rotation angle is computed as 2π times the feature value.
          2. A ring entanglement is applied via controlled-Z (CZ) gates acting on neighboring qubits, with periodic
             boundary conditions.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (n_qubits * n_layers), but got {x.shape[0]}.")
        
        # Loop over each layer
        for layer in range(self.n_layers):
            # For each qubit, apply a single-qubit rotation with angle = 2π * feature_value
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = 2 * np.pi * float(x[feature_index])
                # Determine rotation axis based on layer number (using 1-indexing for clarity)
                if (layer + 1) % 2 == 1:
                    # Odd-numbered layer: use RX rotation
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    # Even-numbered layer: use RY rotation
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply ring-shaped entanglement: CZ gate between each qubit and its neighbor
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits  # periodic boundary condition
                qml.CZ(wires=[qubit, next_qubit])

        # The circuit preparation ends here. No measurement operations are included as per instructions.