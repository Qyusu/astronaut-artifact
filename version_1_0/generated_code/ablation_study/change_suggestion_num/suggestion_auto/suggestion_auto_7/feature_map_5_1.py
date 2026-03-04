import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """Robust Log-Normalized Dual-Layer Block Map with Star Global Entanglement.

    This feature map divides an 80-dimensional input into eight sequential, non-overlapping blocks of 10 features each.
    For each block, a robust pre-processing step is applied to stabilize variance estimation by adding a small constant (ε)
    to the variance. Two encoding layers of RY rotations are applied with scaling factors computed via a logarithmic function:

        αₗ = c₁ * log(1 + ε + Var(x^(l)))
        βₗ = c₂ * log(1 + ε + Var(x^(l)))

    In each block, the first layer of RY rotations encodes the features using αₗ, then a refined intra-block entanglement
    is introduced via a preset CNOT ladder, and finally a second layer of RY rotations is applied using βₗ.
    After processing all blocks sequentially on the same 10-qubit register, a global entanglement layer is applied
    in a star topology using Controlled‑Z (CZ) gates, where a designated central qubit (qubit 0) is connected to all other qubits.

    This design is non‑trainable and emphasizes robustness and noise resilience, and it can be optionally extended
    through redundant encoding if desired.

    Args:
        n_qubits (int): Number of qubits (should be 10 for this design).
        block_size (int, optional): Number of features per block. Default is 10 (80-dimensional input / 8 blocks).
        epsilon (float, optional): Small constant for variance stabilization. Default is 1e-3.
        c1 (float, optional): Scaling constant for the first encoding layer. Default is 1.0.
        c2 (float, optional): Scaling constant for the second encoding layer. Default is 1.0.
    """
    def __init__(self, n_qubits: int, block_size: int = 10, epsilon: float = 1e-3, c1: float = 1.0, c2: float = 1.0) -> None:
        """Initialize the Robust Log-Normalized Dual-Layer Block Map with Star Global Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits.
            block_size (int, optional): Number of features per block. Defaults to 10.
            epsilon (float, optional): Small constant for variance stabilization. Defaults to 1e-3.
            c1 (float, optional): Scaling constant for the first encoding layer. Defaults to 1.0.
            c2 (float, optional): Scaling constant for the second encoding layer. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.input_dim: int = 80

        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")

        self.num_blocks: int = self.input_dim // self.block_size
        if self.num_blocks != 8:
            print(f"Warning: Expected 8 blocks for an 80-dimensional input, got {self.num_blocks} blocks.")

        self.epsilon: float = epsilon
        self.c1: float = c1
        self.c2: float = c2

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Robust Log-Normalized Dual-Layer Block Map with Star Global Entanglement feature map.
        
        The circuit operations are executed in the following order for each block l (0-indexed):
          1. Compute the variance of block l and calculate scaling factors via log normalization:
             αₗ = c₁ * log(1 + ε + Var(x^(l))) and βₗ = c₂ * log(1 + ε + Var(x^(l))).
          2. First encoding layer: Apply single-qubit RY rotations on the 10 qubits with angles = αₗ * x₍l,j₎.
          3. Intra-block entanglement: Apply a refined CNOT ladder to entangle qubits within the block.
          4. Second encoding layer: Apply another layer of RY rotations with angles = βₗ * x₍l,j₎.
        After processing all blocks sequentially on the 10-qubit register, a star global entanglement is applied by
        connecting a designated central qubit (qubit 0) to every other qubit via CZ gates.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")
        
        # Process each block sequentially
        for l in range(self.num_blocks):
            start: int = l * self.block_size
            end: int = start + self.block_size
            block: np.ndarray = x[start:end]
            
            # Compute robust scaling factors using log normalization
            block_variance: float = np.var(block)
            alpha: float = self.c1 * np.log(1 + self.epsilon + block_variance)
            beta: float = self.c2 * np.log(1 + self.epsilon + block_variance)
            
            # First encoding layer: Apply RY rotations with scaling factor alpha
            for j in range(self.block_size):
                angle: float = alpha * block[j]
                qml.RY(phi=angle, wires=[j])
            
            # Intra-block entanglement: Refined CNOT ladder
            # Even-indexed connections
            for j in [0, 2, 4, 6, 8]:
                qml.CNOT(wires=[j, j + 1])
            # Odd-indexed connections
            for j in [1, 3, 5, 7]:
                qml.CNOT(wires=[j, j + 1])
            
            # Second encoding layer: Apply RY rotations with scaling factor beta
            for j in range(self.block_size):
                angle: float = beta * block[j]
                qml.RY(phi=angle, wires=[j])
        
        # Global entanglement: Star topology using CZ gates with central qubit 0
        for j in range(1, self.n_qubits):
            qml.CZ(wires=[0, j])
