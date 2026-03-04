import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Extended Local Connectivity with Butterfly Global CNOT Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers of 10 features each.
    For each layer l, the 10 qubits are encoded by applying a fixed sequence of rotations R_Z, R_X, and R_Y
    with rotation angles calculated as:
        angle = π * s(l) * feature_value,
    where s(l) is a pre-calibrated layer-specific scaling factor. 

    To enhance local correlations, two types of local entanglement are applied in each layer:
      1. Standard adjacent entanglement via CNOT gates between neighboring qubits (qubit j and j+1).
      2. Extended local connectivity by adding skip connections via CNOT gates between qubit j and j+2.
         (For 1-indexed qubits, these are applied for j = 1 to 8, corresponding to (0,2) to (7,9) in 0-index.)
    After processing all layers, a butterfly global entanglement network is applied:
      a. First, CNOT gates pair qubits from the first half with those in the second half (e.g., (0,5), (1,6), ...).
      b. Then, additional CNOT pairs are applied according to the set B = {(1,4), (2,5), (6,9), (7,10)} (0-index:
         {(0,3), (1,4), (5,8), (6,9)}).
    
    Note: Although the design in principle does not depend on the number of qubits, this implementation is
    intended for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, scaling_factors: list = None) -> None:
        """Initialize the Extended Local Connectivity with Butterfly Global CNOT Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this design, n_qubits is typically 10.
            n_layers (int, optional): Number of layers. Default is 8.
            scale (float, optional): Base multiplier for rotation angles (π). Default is np.pi.
            scaling_factors (list, optional): List of layer-specific scaling factors s(l). If None, defaults to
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
        """Construct the quantum circuit for the Extended Local Connectivity with Butterfly Global CNOT Feature Map.
        
        The 80-dimensional input x (for 8 layers and 10 qubits per layer) is processed as follows:
          1. For each layer l, each qubit j is rotated using the sequence R_Z, then R_X, then R_Y with an angle computed as:
                angle = π * s(l) * x[layer * n_qubits + j]
          2. Local entanglement within each layer:
             a. Standard adjacent CNOT gates are applied between qubit j and qubit j+1 (for j=0 to n_qubits-2).
             b. Extended connectivity via skip connections is applied between qubit j and qubit j+2 (for j=0 to n_qubits-3).
          3. Global butterfly entanglement:
             a. Connect qubits from the first half to the corresponding qubits in the second half (for i in 0 to n_qubits/2 - 1).
             b. Apply additional CNOT gates for the pairs: (0,3), (1,4), (5,8), and (6,9).
        
        Args:
            x (np.ndarray): Input data of shape (n_layers * n_qubits,). For n_qubits=10 and n_layers=8, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            # Apply rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_val = x[layer_start + qubit]
                angle = self.scale * self.scaling_factors[layer] * feature_val
                # Fixed rotation sequence: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            
            # Local entanglement within the layer
            # a. Standard adjacent CNOT gates (from qubit j to j+1)
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
            
            # b. Extended skip connection: CNOT between qubit j and j+2
            for j in range(self.n_qubits - 2):
                qml.CNOT(wires=[j, j + 2])
        
        # Global butterfly entanglement network
        # Part 1: Connect qubits from the first half to the corresponding qubits in the second half
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[i, i + self.n_qubits // 2])
        
        # Part 2: Apply additional butterfly connections
        # Convert given 1-indexed pairs {(1,4), (2,5), (6,9), (7,10)} to 0-indexed pairs: {(0,3), (1,4), (5,8), (6,9)}
        butterfly_pairs = [(0, 3), (1, 4), (5, 8), (6, 9)]
        for (p, q) in butterfly_pairs:
            qml.CNOT(wires=[p, q])
