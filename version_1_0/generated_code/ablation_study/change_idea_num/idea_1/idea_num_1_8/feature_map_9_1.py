import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class MeanAdjustedScalingWithDistributedInterLayerEntanglementFeatureMap(BaseFeatureMap):
    """Mean-Adjusted Scaling with Distributed Inter-Layer Entanglement Feature Map.

    This feature map divides an 80-dimensional normalized input into eight blocks, each mapped to a 10-qubit layer.
    For each block, a layer-specific scaling factor is computed as:

        αₗ = Var(x_block) / (Var(x_block) + ε · μ(x_block))

    where μ(x_block) is the mean of the block and ε is a regularization constant. This dynamic scaling adjusts
    the angular range for the Ry rotations such that each qubit is rotated by an angle

        θ = 2π · αₗ · x

    After the rotations, a ring entanglement is applied via controlled-Z (CZ) gates connecting adjacent qubits
    with wrap-around connectivity. To incorporate global correlations, after each block (except the final one),
    two controlled-phase (CP) gates are inserted between consecutive blocks. These CP gates link the first qubit
    of the subsequent block with the last qubit of the current block and vice versa, thereby distributing
    inter-layer entanglement without significantly increasing circuit depth.

    Args:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        n_layers (int): Number of layers (blocks) in the feature map. Each layer encodes n_qubits features. Default is 8.
        epsilon (float): Regularization constant used in the scaling factor computation. Default is 1e-6.
        cp_phase (float): Fixed phase angle for the controlled-phase gates inserted between blocks. Default is π/4.
        normalize_alpha (bool): Optional flag to normalize the computed scaling factor to the [0, 1] range. Default is False.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, epsilon: float = 1e-6,
                 cp_phase: float = np.pi/4, normalize_alpha: bool = False) -> None:
        """Initialize the Mean-Adjusted Scaling with Distributed Inter-Layer Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks) in the feature map. Default is 8.
            epsilon (float): Regularization constant for scaling factor computation. Default is 1e-6.
            cp_phase (float): Phase angle for the controlled-phase gates. Default is π/4.
            normalize_alpha (bool): Whether to normalize the computed scaling factor to [0, 1]. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.epsilon: float = epsilon
        self.cp_phase: float = cp_phase
        self.normalize_alpha: bool = normalize_alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Mean-Adjusted Scaling with Distributed Inter-Layer Entanglement Feature Map.
        
        The circuit is constructed in n_layers blocks. For each block:
          1. Partition the input into a block of n_qubits features.
          2. Compute the scaling factor using the formula:
                 αₗ = Var(x_block) / (Var(x_block) + ε · μ(x_block))
          3. For each qubit in the block, apply an Ry rotation with an angle
                 θ = 2π · αₗ · x_feature
          4. Apply ring entanglement by applying CZ gates between adjacent qubits (with wrap-around).
          5. If the block is not the final one, insert two controlled-phase (CP) gates to
             entangle the boundary qubits of the current block and the next block.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,). For 10 qubits and 8 layers, x should have 80 features.
        """
        expected_length: int = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")
        
        # Process each block (layer) sequentially
        for layer in range(self.n_layers):
            start_index: int = layer * self.n_qubits
            end_index: int = start_index + self.n_qubits
            x_block: np.ndarray = x[start_index:end_index]
            
            # Compute the variance and mean of the block
            block_variance: float = np.var(x_block)
            block_mean: float = np.mean(x_block)
            
            # Compute the scaling factor: αₗ = Var(x_block) / (Var(x_block) + ε · μ(x_block))
            alpha: float = block_variance / (block_variance + self.epsilon * block_mean)
            
            # Optionally normalize αₗ to the [0,1] range
            if self.normalize_alpha:
                alpha = np.clip(alpha, 0, 1)
            
            # Apply Ry rotations for each qubit in the current block
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * alpha * x_block[qubit]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply ring entanglement: CZ gates between each qubit and its neighbor (wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Insert distributed inter-layer entanglement between blocks
            # For all blocks except the final one, apply two CP gates linking boundary qubits
            if layer < self.n_layers - 1:
                # CP gate from the first qubit of the next block to the last qubit of the current block
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[0, self.n_qubits - 1])
                # CP gate from the last qubit of the next block to the first qubit of the current block
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[self.n_qubits - 1, 0])
