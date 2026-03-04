import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class VarianceScaledLayeredRingFeatureMap(BaseFeatureMap):
    """Variance-Scaled Layered Ring Feature Map.

    This feature map divides a normalized 80-dimensional input into eight distinct blocks (layers), each with 10 features.
    For each block, a layer-specific scaling factor is computed based on the variance of its 10 features, supplemented by
    a small regularization constant (epsilon) to prevent issues arising from zero variance. Each qubit in the layer is
    encoded by a single RY rotation, where the rotation angle is given by:

        θ = 2π · (Var(x_block) + ε) · x

    After encoding, a simple ring entanglement is applied via controlled-Z (CZ) gates between adjacent qubits with wrap-
    around connectivity. The resulting quantum state |Φ(x)⟩ forms the basis for the QSVM kernel evaluation:

        K(x, x') = |⟨Φ(x)|Φ(x')⟩|²

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        n_layers (int): Number of layers (blocks) in the feature map. Each layer encodes n_qubits features. Default is 8.
        epsilon (float): Regularization constant to stabilize the variance-based scaling factor. Default is 1e-6.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, epsilon: float = 1e-6) -> None:
        """Initialize the Variance-Scaled Layered Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks) in the feature map. Default is 8.
            epsilon (float): Regularization constant to prevent zero variance issues. Default is 1e-6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Scaled Layered Ring Feature Map.

        The circuit is constructed in n_layers layers. In each layer:
          1. The input vector is partitioned into a block of n_qubits features.
          2. A scaling factor is computed as (variance of the block + epsilon).
          3. Each qubit in the layer is rotated about the Y-axis with an angle of 2π · (variance + epsilon) · feature_value.
          4. A ring entanglement is applied using controlled-Z (CZ) gates between adjacent qubits (with wrap-around connectivity).

        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,). For a default circuit, x should have 80 features.
        """
        expected_length: int = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")
        
        # Process each layer (block) of the input
        for layer in range(self.n_layers):
            start_index: int = layer * self.n_qubits
            end_index: int = start_index + self.n_qubits
            x_block: np.ndarray = x[start_index:end_index]
            
            # Compute the variance of the block and add the regularization constant
            block_variance: float = np.var(x_block)
            scaling_factor: float = block_variance + self.epsilon
            
            # Apply RY rotation for each qubit in the current layer
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * scaling_factor * x_block[qubit]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply ring entanglement using CZ gates with wrap-around connectivity
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
