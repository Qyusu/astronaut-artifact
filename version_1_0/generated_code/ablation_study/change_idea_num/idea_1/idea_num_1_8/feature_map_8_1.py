import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class PerBlockTunedVarianceWithInterLayerEntanglementFeatureMap(BaseFeatureMap):
    """Per-Block Tuned Variance with Inter-Layer Entanglement Feature Map.

    This feature map divides a normalized 80-dimensional input into eight blocks (layers), each of which contains 10 features
    corresponding to a 10-qubit system. For each block, a scaling factor is computed using the normalized variance method:

        α_l = Var(x_block) / (Var(x_block) + ε_l)

    where ε_l is a small regularization constant tuned for that block. Each qubit in the block is then rotated about the Y-axis
    using a rotation angle given by:

        θ = 2π · α_l · x

    After these rotations, a ring entanglement is applied via controlled-Z (CZ) gates between adjacent qubits with wrap-around
    connectivity. Additionally, to promote global feature correlation across blocks, an inter-layer entanglement operation is
    introduced by applying a fixed controlled-phase (CP) gate between qubit 0 and qubit (n_qubits - 1) after each block except
    the final one.

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        n_layers (int): Number of layers (blocks) in the feature map. Default is 8.
        epsilon_list (Optional[List[float]]): List of regularization constants (ε_l) for each block. If None, defaults to [1e-6]*n_layers.
        cp_phase (float): Fixed phase angle for the controlled-phase gate applied between blocks. Default is π/4.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8,
                 epsilon_list: Optional[List[float]] = None, cp_phase: float = np.pi/4) -> None:
        """Initialize the Per-Block Tuned Variance with Inter-Layer Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of blocks (layers) in the feature map. Default is 8.
            epsilon_list (Optional[List[float]]): List of per-block regularization constants. If None, defaults to [1e-6]*n_layers.
            cp_phase (float): Fixed phase angle for the controlled-phase gate. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.cp_phase: float = cp_phase
        if epsilon_list is None:
            self.epsilon_list: List[float] = [1e-6] * n_layers
        else:
            if len(epsilon_list) != n_layers:
                raise ValueError(f"epsilon_list must have length equal to n_layers ({n_layers}).")
            self.epsilon_list = epsilon_list

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Per-Block Tuned Variance with Inter-Layer Entanglement Feature Map.

        The circuit is built sequentially in n_layers blocks. For each block:
          1. Partition the input vector into a block of n_qubits features.
          2. Compute the scaling factor using the normalized variance method:
             α_l = Var(x_block) / (Var(x_block) + ε_l).
          3. Apply an RY rotation on each qubit with an angle: 2π · α_l · x.
          4. Apply ring entanglement by using CZ gates between adjacent qubits (with wrap-around connectivity).
          5. If the block is not the final one, apply a fixed controlled-phase gate between qubit 0 and qubit (n_qubits - 1)
             for inter-layer entanglement.

        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,). For a default configuration, x should have 80 features.
        """
        expected_length: int = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")

        for layer in range(self.n_layers):
            # Determine the feature block for the current layer
            start_index: int = layer * self.n_qubits
            end_index: int = start_index + self.n_qubits
            x_block: np.ndarray = x[start_index:end_index]

            # Compute the variance of the block and the corresponding normalized scaling factor α_l
            block_variance: float = np.var(x_block)
            epsilon_l: float = self.epsilon_list[layer]
            alpha: float = block_variance / (block_variance + epsilon_l)

            # Apply RY rotations for each qubit in the block
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * alpha * x_block[qubit]
                qml.RY(phi=angle, wires=[qubit])

            # Apply ring entanglement using CZ gates between adjacent qubits (with wrap-around connectivity)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Apply inter-layer entanglement if this is not the final block
            if layer < self.n_layers - 1:
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[0, self.n_qubits - 1])
