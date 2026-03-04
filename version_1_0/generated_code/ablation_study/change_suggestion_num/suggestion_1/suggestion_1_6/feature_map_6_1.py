import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Layer-Scaled Butterfly Global CNOT Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential layers, each
    with 10 features. For each layer l, every qubit is rotated with a fixed sequence of rotations
    (R_Z, R_X, then R_Y), where each rotation angle is computed as π multiplied by a layer-specific
    scaling factor s(l) and the corresponding feature value. These fixed, non-trainable scaling
    factors diversify the state-space embedding across layers while maintaining linear encoding.
    Within each layer, local entanglement is induced using a chain of CNOT gates connecting adjacent
    qubits. Following processing all layers, a global butterfly entanglement is applied in two parts:
      1. A set of CNOT gates connects qubits in the first half with the corresponding qubits in the
         second half, i.e. qubit i with qubit i+5 for i=0,...,4 (using 0-indexing).
      2. Additional CNOT pairs are applied on the pairs B = {(0,3), (1,4), (5,8), (6,9)}.

    The overall circuit thus encodes the input into a quantum state and entangles local as well as
    long-range correlations in a butterfly pattern, which can be beneficial for hybrid quantum-classical
    learning tasks on NISQ devices.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, scaling_factors: list = None) -> None:
        """Initialize the Layer-Scaled Butterfly Global CNOT Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this design, typically n_qubits should be 10.
            n_layers (int, optional): Number of sequential layers. Default is 8 (so 80 features in total).
            scale (float, optional): Base scale factor for computing rotation angles (angle = scale * s(l) * feature).
                                       Default is π.
            scaling_factors (list, optional): List of layer-specific scaling factors s(l). If None, a default
                                              list [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5] is used.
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

        The 80-dimensional input x is segmented into n_layers consecutive blocks, each of size n_qubits.
        In each layer l:
          1. For each qubit j, apply a sequence of rotations R_Z, R_X, and R_Y with rotation angles computed as
             angle = π * s(l) * x_{layer*n_qubits + j}.
          2. Apply local entanglement via a chain of CNOT gates connecting adjacent qubits (from qubit 0 to 1, 1 to 2, etc.).
        After processing all layers, apply a global butterfly entangling pattern via:
          a. CNOT gates connecting qubits i and i+5 for i = 0,...,4.
          b. Additional CNOT gates on pairs from the set B = {(0,3), (1,4), (5,8), (6,9)}.

        Args:
            x (np.ndarray): Input data of shape (n_layers * n_qubits,). For n_qubits=10 and n_layers=8, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_val = x[layer_start + qubit]
                # Compute the rotation angle: π * s(l) * feature value
                angle = self.scale * self.scaling_factors[layer] * feature_val
                # Apply rotations in the order: R_Z -> R_X -> R_Y (R_Z is applied first, then R_X, then R_Y)
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)

            # Apply local entanglement: chain of CNOTs between adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement: Butterfly pattern
        # First part: connect qubits 0-4 with qubits 5-9, i.e., for i=0,...,4, apply CNOT(wires=[i, i+5])
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[i, i + self.n_qubits // 2])

        # Second part: Additional CNOT pairs as defined in set B
        # Original set B indices are given in 1-indexing: {(1,4), (2,5), (6,9), (7,10)}
        # Convert them to 0-indexing: {(0,3), (1,4), (5,8), (6,9)}
        additional_pairs = [(0, 3), (1, 4), (5, 8), (6, 9)]
        for pair in additional_pairs:
            qml.CNOT(wires=[pair[0], pair[1]])
