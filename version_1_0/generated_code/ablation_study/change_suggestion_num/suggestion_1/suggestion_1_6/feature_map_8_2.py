import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Layer-Scaled Butterfly Global CNOT with Final Heterogeneous Rotation and Offset Feature Map.

    This feature map partitions an 80-dimensional, PCA-reduced input into 8 layers, each with 10 features, and encodes them
    on a 10-qubit circuit. For each layer l (l = 1,...,8), the circuit applies a fixed triple rotation sequence
    on every qubit in the order: R_Z, then R_X, then R_Y, with rotation angles defined as:
        angle = π * s(l) * x,
    where s(l) is a fixed layer-specific scaling factor. Subsequently, local entanglement is introduced via adjacent
    CNOT gates.

    After processing all layers, a butterfly global entanglement network is employed. This network consists of two sets:
      1. CNOT gates connecting qubits i and i+5 for i = 1,...,5 (in 0-indexed notation, wires (0,5), (1,6), ...,(4,9)).
      2. Additional strategically placed CNOT gates on fixed qubit pairs: (1,4), (2,5), (6,9), (7,10) which correspond
         to 0-indexed pairs: (0,3), (1,4), (5,8), (6,9).

    To further enhance expressiveness and mitigate kernel saturation, a final re-uploading layer is appended. In this layer,
    classical data from the first block (features x₁ to x₁₀) is re-introduced with an added fixed offset δ (default δ = 0.1).
    The rotation angles in this stage are computed as:
        angle_final = π * s_final * (x + δ),
    and are applied in a different order: R_Y, then R_Z, then R_X. This fixed, non-trainable encoding preserves hardware
    efficiency and predictable circuit behavior.

    Note: Although the design is conceptually independent of the number of qubits, this implementation is intended for use
    on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi,
                 scaling_factors: list = None, s_final: float = 1.0, offset: float = 0.1) -> None:
        """Initialize the Layer-Scaled Butterfly Global CNOT with Final Heterogeneous Rotation and Offset Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For this design, typically n_qubits = 10.
            n_layers (int, optional): Number of layers; default is 8 (implying 80 input features).
            scale (float, optional): Base multiplier for rotation angles (typically π). Default is np.pi.
            scaling_factors (list, optional): A list of layer-dependent scaling factors s(l) for layers 1..n_layers. 
                                              If None and n_layers equals 8, defaults to [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
            s_final (float, optional): Scaling factor for the final re-upload stage. Default is 1.0.
            offset (float, optional): Fixed offset δ added to the input in the final re-upload stage. Default is 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.scale = scale
        self.s_final = s_final
        self.offset = offset

        if scaling_factors is None:
            if n_layers == 8:
                self.scaling_factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
            else:
                # Generate a simple linear progression if n_layers is different
                self.scaling_factors = [0.8 + 0.1 * i for i in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must equal n_layers ({n_layers}).")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layer-Scaled Butterfly Global CNOT with Final Heterogeneous Rotation and Offset.
        
        The input x is expected to be an 80-dimensional array (or n_layers * n_qubits elements).
        It is partitioned into n_layers blocks, each of size n_qubits. For each layer l (0-indexed):
          1. For each qubit j, apply rotations in order: R_Z, then R_X, then R_Y with angle = π * s(l) * x[layer* n_qubits + j].
          2. Apply local entanglement using adjacent CNOT gates (from qubit j to j+1).
        
        After all layers are processed, a butterfly global entanglement network is applied:
          a. Apply CNOT gates connecting qubits i and i + n_qubits//2 for i = 0 to (n_qubits//2 - 1).
          b. For a 10-qubit circuit, apply additional CNOT gates on fixed pairs: (0,3), (1,4), (5,8), (6,9).
        
        Finally, a re-upload stage is executed where data from the first block (features x[0] to x[9]) is re-encoded with
        an added fixed offset δ. In this stage, the rotation angles become π * s_final * (x + δ) and are applied in the
        order R_Y, then R_Z, then R_X.
        
        Args:
            x (np.ndarray): Input data array of shape (n_layers * n_qubits,). For default settings, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")
        
        # Process each layer
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            for qubit in range(self.n_qubits):
                feature_val = x[layer_start + qubit]
                angle = self.scale * self.scaling_factors[layer] * feature_val
                # Apply rotations in order: R_Z, then R_X, then R_Y (effective: R_Y · R_X · R_Z)
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            
            # Local entanglement: adjacent CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
        
        # Global butterfly entanglement network
        # Part 1: Connect qubits in the first half with those in the second half
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[i, i + self.n_qubits // 2])
        
        # Part 2: Additional butterfly connections specific to a 10-qubit architecture
        if self.n_qubits == 10:
            # Fixed pairs (using 0-indexing): (0,3), (1,4), (5,8), (6,9)
            butterfly_pairs = [(0, 3), (1, 4), (5, 8), (6, 9)]
            for (p, q) in butterfly_pairs:
                qml.CNOT(wires=[p, q])
        
        # Final re-upload stage with offset using the first block's features (x[0] to x[9])
        for qubit in range(self.n_qubits):
            feature_val = x[qubit]  # re-upload from the first block
            angle_final = self.scale * self.s_final * (feature_val + self.offset)
            # Apply rotations in the order: R_Y, then R_Z, then R_X (effective: R_X · R_Z · R_Y)
            qml.RY(phi=angle_final, wires=qubit)
            qml.RZ(phi=angle_final, wires=qubit)
            qml.RX(phi=angle_final, wires=qubit)
