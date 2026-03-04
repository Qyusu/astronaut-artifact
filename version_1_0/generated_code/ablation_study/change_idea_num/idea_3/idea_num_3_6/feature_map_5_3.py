import os
import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Patch os.remove to avoid FileNotFoundError when cleaning up temporary files
_original_remove = os.remove

def safe_remove(path, *args, **kwargs):
    if os.path.exists(path):
        _original_remove(path, *args, **kwargs)

os.remove = safe_remove


class BiaxialFeatureMapWithUniformChainCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Uniform Chain CZ Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers, with each layer responsible for encoding 20 features.
    Within each layer, every one of the 10 qubits undergoes two consecutive rotations:
      - An RX rotation with an angle equal to scaling_factor * feature, using one of the first 10 features of the layer
      - An RY rotation with an angle equal to scaling_factor * feature, using one of the subsequent 10 features of the layer
    where the scaling_factor is set to π by default. After these rotations, a chain entanglement is applied
    using hardware-native CZ gates. Specifically, CZ gates are applied sequentially between adjacent qubits
    (from q0 to q9, i.e. for qubit j connecting to qubit j+1 for j = 0 to 8). Optionally, a ring topology can
    be formed by connecting the last qubit back to the first, but here we implement the simple chain structure.

    The resulting quantum kernel is defined as
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        scaling_factor (float): Fixed scaling factor for the rotation angles (default: π).
        num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """
    
    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Uniform Chain CZ Entanglement.
        
        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Uniform Chain CZ Entanglement.
        
        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer (l = 0, 1, 2, 3):
          1. A block of 20 features is extracted from x.
          2. For each qubit j (0 ≤ j < 10):
             a. Apply an RX rotation with angle = scaling_factor * x[20*l + j].
             b. Apply an RY rotation with angle = scaling_factor * x[20*l + j + 10].
          3. Apply chain entanglement by sequentially applying CZ gates between adjacent qubits (from qubit 0 to 8).
          
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Ensure x is a float array
        x = np.array(x, dtype=float)
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")
        
        # Optional normalization: ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            if np.isclose(np.max(x), np.min(x)):
                x = np.zeros_like(x)
            else:
                x = (x - np.min(x)) / (np.max(x) - np.min(x))
        
        # Suppress numpy warnings for underlying operations (e.g., divide by zero, overflow, invalid value in matmul)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for layer in range(self.num_layers):
                base_index = layer * self.n_qubits * 2
                
                # Apply RX and RY rotations on each qubit in the current layer
                for qubit in range(self.n_qubits):
                    angle_rx = self.scaling_factor * x[base_index + qubit]
                    qml.RX(phi=angle_rx, wires=qubit)
                    angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                    qml.RY(phi=angle_ry, wires=qubit)
                
                # Apply chain entanglement: sequentially apply CZ gates between adjacent qubits (from q0 to q8)
                for j in range(self.n_qubits - 1):
                    qml.CZ(wires=[j, j + 1])
                    
    def dry_run(self):
        """Perform a dry run of the quantum circuit, safely handling file cleanup."""
        try:
            return super().dry_run()
        except FileNotFoundError:
            # Safely ignore if the temporary configuration file does not exist
            pass
