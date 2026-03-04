import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class VarianceNormalizedLayeredFeatureMap(BaseFeatureMap):
    """Variance-Normalized Layered Feature Map.

    This feature map partitions an 80-dimensional normalized input into eight separate blocks, each corresponding to a layer
    in a 10-qubit quantum circuit. Within each block, a layer-specific scaling factor (α_l) is computed from the variance
    of its 10 features using the formula:

        α_l = Var(x_block) / (Var(x_block) + ε)

    where ε is a small regularization constant to prevent numerical instability when the variance is very low. Each qubit in the
    layer is then encoded via a single RY rotation gate with the angle determined as:

        θ = 2π · α_l · x

    After encoding, a ring entanglement is applied using controlled-Z (CZ) gates connecting adjacent qubits in a wrap-around
    topology. This yields the quantum state |Φ(x)⟩ used for kernel evaluations in QSVM classification.

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        n_layers (int): Number of layers (blocks). Each layer encodes n_qubits features. Default is 8.
        epsilon (float): A small regularization constant to stabilize the variance computation. Default is 1e-6.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, epsilon: float = 1e-6) -> None:
        """Initialize the Variance-Normalized Layered Feature Map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks) in the feature map. Default is 8.
            epsilon (float): Regularization constant for variance stabilization. Default is 1e-6.
        """
        # Although the design is independent of n_qubits, the default configuration corresponds to 80 features (8 layers * 10 qubits).
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Normalized Layered Feature Map.
        
        The circuit is constructed over n_layers layers. For each layer:
          1. Partition the input vector into a block of n_qubits features.
          2. Compute the variance of the block and derive the scaling factor:
             α_l = Var(x_block) / (Var(x_block) + ε).
          3. Apply an RY rotation on each qubit with an angle of 2π * α_l * feature_value.
          4. Apply ring entanglement by connecting adjacent qubits with CZ gates (with wrap-around connectivity).
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,). For a default circuit, x should have 80 features.
        """
        expected_length: int = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")

        # Process each layer independently
        for layer in range(self.n_layers):
            start: int = layer * self.n_qubits
            end: int = start + self.n_qubits
            x_block: np.ndarray = x[start:end]

            # Compute the variance of the block and the corresponding scaling factor α_l
            variance: float = np.var(x_block)
            alpha: float = variance / (variance + self.epsilon)

            # Apply RY rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * alpha * x_block[qubit]
                qml.RY(phi=angle, wires=[qubit])

            # Apply ring entanglement: connect each qubit with its neighbor (with wrap-around connectivity)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
