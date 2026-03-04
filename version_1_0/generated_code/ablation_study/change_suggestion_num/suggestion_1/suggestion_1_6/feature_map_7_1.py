import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Layer-Scaled Butterfly Global CNOT Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers of 10 features each. For
    each layer l, every qubit (of the 10 qubits) is encoded by applying three fixed rotations in the order
    R_Z, R_X, and R_Y, with rotation angles computed as:
         angle = π * s(l) * feature_value,
    where s(l) is a layer-specific scaling factor. Local entanglement is achieved by applying adjacent CNOT
    gates (linking qubit j with qubit j+1) within each layer. After all layers are processed, a global
    butterfly entanglement network is applied using CNOT gates. This global entanglement consists of two parts:
      1. CNOT gates connecting qubits from the first half to the corresponding qubits in the second half
         (i.e. (qubit 1, qubit 6), (2,7), ..., (5,10) in 1-indexed notation, or (0,5), (1,6), ..., (4,9) in 0-indexed).
      2. Additional CNOT connections defined by the set B = {(1,4), (2,5), (6,9), (7,10)} in 1-indexed
         notation, which correspond to {(0,3), (1,4), (5,8), (6,9)} in 0-indexed notation.
    
    Note: Although the design does not a priori depend on the number of qubits, this implementation
    is intended for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, scaling_factors: list = None) -> None:
        """Initialize the Layer-Scaled Butterfly Global CNOT Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For this design, n_qubits is typically 10.
            n_layers (int, optional): Number of layers (each with n_qubits features). Default is 8.
            scale (float, optional): Base multiplier for rotation angles (π). Default is np.pi.
            scaling_factors (list, optional): A list of layer-specific scaling factors s(l). If None, defaults to
                                              [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        
        if scaling_factors is None:
            # Default scaling factors for 8 layers
            self.scaling_factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must equal n_layers ({n_layers}).")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layer-Scaled Butterfly Global CNOT Feature Map.
        
        The 80-dimensional input x (for 8 layers and 10 qubits per layer) is processed as follows:
          1. For each layer l, each qubit j (0-indexed) is rotated with the sequence R_Z, R_X, R_Y using an angle
             computed as: angle = π * s(l) * x[layer * n_qubits + j].
          2. Within each layer, local entanglement is introduced by applying adjacent CNOT gates between qubits j and j+1.
          3. After all layers, a butterfly global entanglement network is applied:
             a. First, apply CNOT gates connecting qubits from the first half to the corresponding qubits in the second half,
                i.e. for i in 0 to 4, apply CNOT between qubit i and qubit i+5.
             b. Then, apply additional CNOT gates for the pairs defined by B = {(0,3), (1,4), (5,8), (6,9)}.
        
        Args:
            x (np.ndarray): Input data of shape (n_layers * n_qubits,). For n_qubits=10 and n_layers=8, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            # Apply the sequence of rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_val = x[layer_start + qubit]
                angle = self.scale * self.scaling_factors[layer] * feature_val
                # Apply rotations in the order: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            
            # Apply local entanglement within the layer using adjacent CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
        
        # Global butterfly entanglement network
        # Part 1: Connect qubits from the first half to the corresponding qubits in the second half
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[i, i + self.n_qubits // 2])
        
        # Part 2: Apply additional CNOT gates for butterfly connections
        # The pairs given (in 1-indexed notation: (1,4), (2,5), (6,9), (7,10)) are converted to 0-indexed:
        butterfly_pairs = [(0, 3), (1, 4), (5, 8), (6, 9)]
        for (p, q) in butterfly_pairs:
            qml.CNOT(wires=[p, q])
