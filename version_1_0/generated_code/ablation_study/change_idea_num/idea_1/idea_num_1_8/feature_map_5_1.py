import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class EnhancedStatisticalScaledLayeredQuantumFeatureMap(BaseFeatureMap):
    """Enhanced Statistical-Scaled Layered Quantum Feature Map.

    This feature map divides a normalized 80-dimensional input into eight blocks, each containing 10 features, and
    encodes each block in a corresponding layer of a 10-qubit quantum circuit. For each block, a layer-specific
    scaling factor (αₗ) is computed based on the mean absolute deviation (MAD) of the block's features, with a
    small regularization constant (ε) added to prevent zero scaling. Each qubit in the block is then rotated about
    the Y axis using an angle of 2π · (MAD + ε) · x, thereby achieving a linear, non-trainable encoding. 

    After the rotational encoding, a ring entanglement is established by applying controlled-Z (CZ) gates between
    adjacent qubits (with wrap-around connectivity). Additionally, a fixed controlled-phase (CP) gate is applied
    between the first and last qubits of each layer to capture global correlations.

    The final quantum state |Φ(x)⟩, obtained from the sequential application of these layer-specific unitaries, 
    is used to compute the kernel K(x, x') = |⟨Φ(x)|Φ(x')⟩|² for QSVM classification.

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        n_layers (int): Number of layers (blocks) in the feature map. Each layer encodes n_qubits features. Default is 8.
        epsilon (float): Small regularization constant to stabilize the scaling factor computation. Default is 1e-6.
        cp_phase (float): Fixed phase angle for the controlled-phase gate applied between the first and last qubits. Default is π/4.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, epsilon: float = 1e-6, cp_phase: float = np.pi/4) -> None:
        """Initialize the Enhanced Statistical-Scaled Layered Quantum Feature Map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks) in the feature map. Default is 8.
            epsilon (float): Regularization constant for stabilizing the scaling factor. Default is 1e-6.
            cp_phase (float): Fixed phase for the controlled-phase gate. Default is π/4.
        """
        # Initialize the base feature map
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.epsilon: float = epsilon
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Statistical-Scaled Layered Quantum Feature Map.
        
        The circuit is composed of n_layers layers. For each layer:
          1. Partition the input vector into a block of n_qubits features.
          2. Compute the mean absolute deviation (MAD) of the block and derive the scaling factor as (MAD + ε).
          3. Apply an RY rotation on each qubit with an angle of 2π · (MAD + ε) · feature_value.
          4. Introduce ring entanglement by applying CZ gates between adjacent qubits with wrap-around connectivity.
          5. Apply a fixed controlled-phase gate between the first and last qubits to capture global correlations.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits, ). For a default circuit, x should
                            have 80 features.
        """
        expected_length: int = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")

        # Process each layer (block) independently
        for layer in range(self.n_layers):
            start_index: int = layer * self.n_qubits
            end_index: int = start_index + self.n_qubits
            x_block: np.ndarray = x[start_index:end_index]

            # Compute the Mean Absolute Deviation (MAD) for the block
            block_mean: float = np.mean(x_block)
            mad: float = np.mean(np.abs(x_block - block_mean))
            scaling_factor: float = mad + self.epsilon

            # Apply RY rotations for each qubit in the current layer using the scaling factor
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * scaling_factor * x_block[qubit]
                qml.RY(phi=angle, wires=[qubit])

            # Apply ring entanglement: CZ gates between each qubit and its adjacent qubit (with wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Apply an additional fixed controlled-phase gate between the first and last qubits to capture global correlations
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[0, self.n_qubits - 1])
