import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Sequential Dual-Layer Ring Entanglement Map.

    This feature map processes an 80-dimensional input which is divided into eight sequential, non-overlapping
    blocks of 10 features each. For each block l, the circuit performs the following sequence on a fixed 10-qubit register:
      1. Compute the variance of the block and normalize it using the maximum variance among all blocks with an added
         small constant ε for numerical stability.
      2. Apply a first layer of single-qubit RY rotations with angles = αₗ * feature_value, where
             αₗ = c₁ * (Var(x^(l)) / (max_k{Var(x^(k))} + ε)).
      3. Apply an intra-block entangling CNOT ladder to capture local correlations.
      4. Apply a second layer of single-qubit RY rotations with angles = βₗ * feature_value, where
             βₗ = c₂ * (Var(x^(l)) / (max_k{Var(x^(k))} + ε)).
      5. After processing all blocks sequentially, apply a global ring entanglement using CZ gates in a
         ring topology (each qubit entangled with its immediate neighbor and the last qubit entangled with the first) to
         integrate local features into a global representation.

    The circuit is designed to be executed on a 10-qubit simulator.

    Args:
        n_qubits (int): Number of qubits (should be 10 for this feature map).
        block_size (int, optional): Number of features per block. Defaults to 10.
        c1 (float, optional): Scaling constant for the first RY layer. Defaults to 1.0.
        c2 (float, optional): Scaling constant for the second RY layer. Defaults to 1.0.
        epsilon (float, optional): A small constant added to the denominator for numerical stability. Defaults to 1e-8.
    """
    def __init__(self, n_qubits: int, block_size: int = 10, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.input_dim: int = 80  # Input dimension after PCA reduction

        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")

        self.num_blocks: int = self.input_dim // self.block_size
        # The circuit operates on a fixed register such that n_qubits equals block_size (i.e., 10).
        if self.n_qubits != self.block_size:
            raise ValueError(f"For this feature map, n_qubits ({self.n_qubits}) must equal block_size ({self.block_size}).")

        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Sequential Dual-Layer Ring Entanglement Map.

        The 80-dimensional input x is split into eight blocks of 10 features each. For each block:
          1. Compute the variance and normalize it using (max_variance + epsilon) for stability.
          2. Apply a first layer of RY rotations with angles = αₗ * feature_value, where
                 αₗ = c1 * (Var(x^(l)) / (max_variance + epsilon)).
          3. Apply an intra-block CNOT ladder to entangle the qubits within the block.
          4. Apply a second layer of RY rotations with angles = βₗ * feature_value, where
                 βₗ = c2 * (Var(x^(l)) / (max_variance + epsilon)).
          5. Finally, apply a global ring entanglement using CZ gates linking each qubit to
             its neighbor in a circular fashion.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")

        # Compute variances for each block
        block_variances = []
        for blk in range(self.num_blocks):
            start = blk * self.block_size
            end = start + self.block_size
            block = x[start:end]
            block_variances.append(np.var(block))

        # Determine the maximum variance among all blocks for normalization (with stability epsilon)
        max_variance = max(block_variances)

        # Process each block sequentially
        for blk in range(self.num_blocks):
            start = blk * self.block_size
            end = start + self.block_size
            block = x[start:end]
            blk_var = block_variances[blk]

            # Compute scaling factors with epsilon added to the denominator
            alpha = self.c1 * (blk_var / (max_variance + self.epsilon))
            beta  = self.c2 * (blk_var / (max_variance + self.epsilon))

            # First encoding layer: apply RY rotations with angle = alpha * feature value for each qubit
            for j in range(self.block_size):
                angle = alpha * block[j]
                qml.RY(phi=angle, wires=[j])

            # Intra-block entanglement: apply a CNOT ladder to entangle qubits locally
            # First stage of CNOT gates on even-indexed qubits
            for j in range(0, self.n_qubits - 1, 2):
                qml.CNOT(wires=[j, j + 1])
            # Second stage of CNOT gates on odd-indexed qubits
            for j in range(1, self.n_qubits - 1, 2):
                qml.CNOT(wires=[j, j + 1])

            # Second encoding layer: apply RY rotations with angle = beta * feature value for each qubit
            for j in range(self.block_size):
                angle = beta * block[j]
                qml.RY(phi=angle, wires=[j])

        # Global entanglement: apply a fixed ring topology of CZ gates
        # Apply CZ gate between each neighboring qubit in a ring (0-1, 1-2, ..., 8-9, and closing the ring with 9-0)
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring
        qml.CZ(wires=[self.n_qubits - 1, 0])
