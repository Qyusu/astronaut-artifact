import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class NormalizedVarianceScaledLayeredRingFeatureMap(BaseFeatureMap):
    """Normalized Variance-Scaled Layered Ring Feature Map.

    This feature map divides an 80-dimensional normalized input into eight distinct blocks, each mapped to a layer of a
    10-qubit quantum circuit. For each block, a layer-specific scaling factor is computed using the normalized variance method:

        αₗ = Var(x_block) / (Var(x_block) + ε)

    where ε is a small regularization constant. Each qubit in the block is then encoded with a single RY rotation
    having an angle given by:

        θ = 2π · αₗ · x

    After the rotations, a ring entanglement is implemented by applying controlled-Z (CZ) gates between adjacent qubits
    with wrap-around connectivity. This design maintains a low circuit depth while capturing local intra-block correlations,
    making it suitable for kernel evaluations in QSVM classification.

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        n_layers (int): Number of layers (blocks) in the feature map. Each layer encodes n_qubits features. Default is 8.
        epsilon (float): Regularization constant to avoid division by zero when computing the normalized variance. Default is 1e-6.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, epsilon: float = 1e-6) -> None:
        """Initialize the Normalized Variance-Scaled Layered Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks) in the feature map. Default is 8.
            epsilon (float): Regularization constant for the normalized variance computation. Default is 1e-6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Normalized Variance-Scaled Layered Ring Feature Map.
        
        The circuit is built over n_layers layers. For each layer:
          1. The input vector is partitioned into a block of n_qubits features.
          2. A scaling factor is computed using the normalized variance method:
                 αₗ = Var(x_block) / (Var(x_block) + ε).
          3. Each qubit in the layer is rotated about the Y-axis using an angle:
                 θ = 2π · αₗ · x, where x is the corresponding feature value.
          4. A ring entanglement is applied through CZ gates between adjacent qubits (with wrap-around connectivity).
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits, ). For a default configuration,
                            x should have 80 features.
        """
        expected_length: int = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")
        
        # Process each layer (block) of the input
        for layer in range(self.n_layers):
            start_index: int = layer * self.n_qubits
            end_index: int = start_index + self.n_qubits
            x_block: np.ndarray = x[start_index:end_index]
            
            # Compute block variance and determine the normalized scaling factor
            block_variance: float = np.var(x_block)
            alpha: float = block_variance / (block_variance + self.epsilon)
            
            # Apply RY rotation on each qubit in the block
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * alpha * x_block[qubit]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply ring entanglement with CZ gates connecting adjacent qubits (wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
