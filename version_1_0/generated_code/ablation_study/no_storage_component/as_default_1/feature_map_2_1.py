import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class HybridEntanglementModulatedFeatureMap(BaseFeatureMap):
    """
    Hybrid Entanglement Modulated Feature Map.

    This feature map prepares an equal superposition by applying Hadamard gates to all qubits.
    The 80-dimensional classical input is divided into 8 layers (assuming 10 qubits, hence 10 features per layer).
    For each layer j, a non-trainable, layer-specific scaling factor c_j is used to map each feature to a rotation
    angle for an R_y gate. In odd-numbered layers (j odd, i.e. layer index 0, 2, 4, ...), full pairwise entanglement is
    introduced via controlled-Z (CZ) gates between every pair of qubits. In even-numbered layers (j even, i.e. layer
    index 1, 3, 5, ...), a block-wise entanglement strategy splits the qubits into two blocks (qubits 1–5 and 6–10)
    and applies CZ gates only within each block.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_q) ∏_{j=1}^{8} [ (∏_{i=1}^{10} R_y(c_j * x_{10(j-1)+i})) · E_j ],
      where
          E_j = { ∏_{q<r} CZ_{q,r},    if j is odd
                  (∏_{q,r in block1} CZ_{q,r}) (∏_{q,r in block2} CZ_{q,r}),    if j is even }.

    Args:
        BaseFeatureMap: The base feature map class to be extended.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, scaling_factors: Optional[List[float]] = None) -> None:
        """
        Initialize the Hybrid Entanglement Modulated Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Defaults to 8.
            scaling_factors (List[float], optional): A list of layer-specific scaling factors c_j. Must have length equal to layers.
                                                     If None, a default scaling factor of 1.0 is used for all layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * layers
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length equal to layers ({layers}), but got {len(scaling_factors)}.")
            self.scaling_factors: List[float] = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Entanglement Modulated Feature Map.

        The circuit follows these steps:
          1. Applies Hadamard gates to all qubits to prepare an equal superposition.
          2. Divides the 80-dimensional input into 'layers' groups of 'n_qubits' features each.
          3. For each layer, applies R_y rotations on each qubit with angle = c_j * feature_value.
          4. Implements entanglement based on the layer index:
             - In odd-numbered layers (j=1,3,... corresponding to layer indices 0,2,...), full pairwise CZ entanglement is applied.
             - In even-numbered layers (j=2,4,... corresponding to layer indices 1,3,...), block-wise CZ entanglement is applied
               within two blocks (first half and second half of the qubits).

        Args:
            x (np.ndarray): Input data of shape (n_qubits * layers, ). For 10 qubits and 8 layers, expected length is 80.
        """
        expected_length: int = self.n_qubits * self.layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")

        # Step 1: Apply Hadamard gate to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])

        # Process each layer
        for layer in range(self.layers):
            # Extract the corresponding group of features
            start_index: int = layer * self.n_qubits
            group: np.ndarray = x[start_index : start_index + self.n_qubits]

            # Apply R_y rotations using the layer-specific scaling factor c_j
            c_j: float = self.scaling_factors[layer]
            for i in range(self.n_qubits):
                angle: float = c_j * group[i]
                qml.RY(phi=angle, wires=[i])

            # Apply entanglement based on layer parity
            # Note: Using 1-indexing for layer in the description: layer j is odd if (j % 2 == 1).
            # In our 0-indexed loop, layers with even index (0, 2, ...) correspond to odd-numbered layers.
            if layer % 2 == 0:
                # Odd-numbered layer: full pairwise entanglement via CZ gates
                for q in range(self.n_qubits - 1):
                    for r in range(q + 1, self.n_qubits):
                        qml.CZ(wires=[q, r])
            else:
                # Even-numbered layer: block-wise entanglement
                # Split qubits into two blocks. If n_qubits is even, each block has n_qubits/2 qubits
                if self.n_qubits % 2 == 0:
                    block_size: int = self.n_qubits // 2
                    # Block 1: qubits 0 to block_size - 1
                    for q in range(0, block_size - 1):
                        for r in range(q + 1, block_size):
                            qml.CZ(wires=[q, r])
                    # Block 2: qubits block_size to n_qubits - 1
                    for q in range(block_size, self.n_qubits - 1):
                        for r in range(q + 1, self.n_qubits):
                            qml.CZ(wires=[q, r])
                else:
                    # If the number of qubits is odd, fall back to full entanglement for simplicity
                    for q in range(self.n_qubits - 1):
                        for r in range(q + 1, self.n_qubits):
                            qml.CZ(wires=[q, r])
