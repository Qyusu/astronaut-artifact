import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Compact Sequential Dual-Layer Ring Map.

    This feature map divides the 80-dimensional (PCA-reduced) input into eight sequential, non-overlapping
    blocks of 10 features, which are processed on a fixed 10-qubit register. For each block l, the circuit:
      1. Computes the variance of the block and determines scaling factors:
            αₗ = c1 * (Var(x^(l)) / (max_k{Var(x^(k))} + ε))
            βₗ = c2 * (Var(x^(l)) / (max_k{Var(x^(k))} + ε))
      2. Applies a first layer of single-qubit RY rotations on each qubit with angles given by αₗ * x
      3. Applies an intra-block entanglement via a preset CNOT ladder connecting adjacent qubits
      4. Applies a second layer of single-qubit RY rotations with angles given by βₗ * x
    After processing all blocks sequentially, a global entanglement layer is applied via a ring topology of
    CZ gates that connect qubits 1–2, 2–3, …, 10–1.

    An optional refinement is suggested to dynamically adjust the stability constant ε and the scaling
    factors c1 and c2 based on the distribution of block variances to mitigate low-variance effects.

    Note:
      - The input vector is expected to have 80 features.
      - Although the design is formulated in a way that does not depend on the number of qubits,
        the current implementation is for a fixed 10-qubit register.
    """
    def __init__(self, n_qubits: int, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8) -> None:
        """Initialize the Compact Sequential Dual-Layer Ring Map feature map.

        Args:
            n_qubits (int): Number of qubits. For this feature map, it is expected to be 10.
            c1 (float, optional): Scaling constant for the first RY rotation layer. Default is 1.0.
            c2 (float, optional): Scaling constant for the second RY rotation layer. Default is 1.0.
            epsilon (float, optional): Stability constant for numerical stability. Default is 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("Compact Sequential Dual-Layer Ring Map requires n_qubits to be 10.")
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80  # Expecting an 80-dimensional input vector
        self.num_blocks: int = 8
        self.block_size: int = 10
        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Compact Sequential Dual-Layer Ring Map.

        The circuit performs the following steps:
          1. Reshape the 80-dimensional input into 8 blocks of 10 features each.
          2. For each block l:
               a. Compute the variance of the block and the scaling factors:
                     αₗ = c1 * (Var(x^(l)) / (max_variance + ε))
                     βₗ = c2 * (Var(x^(l)) / (max_variance + ε))
               b. Apply the first layer of RY rotations on each qubit with angles αₗ * x_i.
               c. Apply an intra-block CNOT ladder to entangle the qubits:
                     For qubits 0 to 8, apply CNOT(qubit, qubit+1).
               d. Apply the second layer of RY rotations on each qubit with angles βₗ * x_i.
          3. Apply a final global entanglement layer using CZ gates in a ring topology:
                 Connect qubits 0-1, 1-2, ..., 8-9 and finally qubit 9 to qubit 0.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, got {x.shape[0]}.")

        # Reshape the input into 8 blocks of 10 features each
        blocks = np.reshape(x, (self.num_blocks, self.block_size))

        # Compute variance for each block
        block_variances = [np.var(block) for block in blocks]
        max_variance = max(block_variances)

        # Process each block sequentially
        for l in range(self.num_blocks):
            block = blocks[l]
            var_l = block_variances[l]

            # Dynamically adjust scaling factors based on block variance distribution
            alpha = self.c1 * (var_l / (max_variance + self.epsilon))
            beta = self.c2 * (var_l / (max_variance + self.epsilon))

            # First layer: RY rotations with angle = alpha * (feature value) on each qubit
            for j in range(self.block_size):
                angle = alpha * block[j]
                qml.RY(phi=angle, wires=[j])

            # Intra-block entanglement: preset CNOT ladder (from qubit 0 to 8)
            for j in range(self.block_size - 1):
                qml.CNOT(wires=[j, j + 1])

            # Second layer: RY rotations with angle = beta * (feature value) on each qubit
            for j in range(self.block_size):
                angle = beta * block[j]
                qml.RY(phi=angle, wires=[j])

        # Global entanglement: apply CZ gates in a ring topology
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Connect the last qubit back to the first to complete the ring
        qml.CZ(wires=[self.n_qubits - 1, 0])
