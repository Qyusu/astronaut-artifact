import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Unified Dual-Layer Ring Entanglement Map.

    This feature map processes an 80-dimensional, PCA-reduced input by splitting it into eight sequential
    non-overlapping blocks of 10 features. Each block is encoded on a fixed 10-qubit register as follows:
      1. Compute the variance of the block.
      2. Apply a first layer of single-qubit RY rotations with angles determined by:
         αₗ = c1 * (Var(x^(l)) / (maxₖ{Var(x^(k))} + ε)) * x
      3. Apply an intra-block CNOT ladder to entangle adjacent qubits.
      4. Apply a second layer of single-qubit RY rotations with angles determined by:
         βₗ = c2 * (Var(x^(l)) / (maxₖ{Var(x^(k))} + ε)) * x
    Finally, a global entanglement layer is applied via a ring of CZ gates connecting adjacent qubits
    (with qubit 10 entangled back to qubit 1).

    Note:
      - Although the input has 80 features (8 blocks × 10 features), the circuit is implemented on a fixed
        10-qubit register using sequential data re-uploading.
    """
    def __init__(self, n_qubits: int, c1: float = 1.0, c2: float = 1.0, epsilon: float = 1e-8) -> None:
        """Initialize the Unified Dual-Layer Ring Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits. For this feature map, it must be 10.
            c1 (float, optional): Scaling constant for the first RY rotation layer. Default is 1.0.
            c2 (float, optional): Scaling constant for the second RY rotation layer. Default is 1.0.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("For Unified Dual-Layer Ring Entanglement Map, n_qubits must be 10.")
        self.n_qubits: int = n_qubits
        self.input_dim: int = 80  # The input vector is expected to have 80 features
        self.num_blocks: int = 8
        self.block_size: int = 10
        self.c1: float = c1
        self.c2: float = c2
        self.epsilon: float = epsilon

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Unified Dual-Layer Ring Entanglement Map.

        The circuit processes 8 sequential blocks on a 10-qubit register. For each block l:
          1. Calculate the variance of the block and determine scaling factors:
             αₗ = c1 * (Var(x^(l)) / (max_var + ε))
             βₗ = c2 * (Var(x^(l)) / (max_var + ε))
          2. Apply a first RY rotation layer on each qubit with angles αₗ * x_i
          3. Insert an intra-block CNOT ladder across qubits 0 to 9
          4. Apply a second RY rotation layer with angles βₗ * x_i
        After processing all blocks, a global entanglement layer is applied via CZ gates in a ring topology.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, got {x.shape[0]}.")

        # Reshape the input into 8 blocks of 10 features each
        blocks = np.reshape(x, (self.num_blocks, self.block_size))

        # Compute the variance for each block
        block_variances = [np.var(block) for block in blocks]
        max_variance = max(block_variances)

        # Process each block sequentially
        for l in range(self.num_blocks):
            block = blocks[l]
            var_l = block_variances[l]

            # Compute scaling factors for the block
            alpha = self.c1 * (var_l / (max_variance + self.epsilon))
            beta = self.c2 * (var_l / (max_variance + self.epsilon))

            # First RY rotation layer: apply on each qubit using the block's features
            for j in range(self.block_size):
                angle = alpha * block[j]
                qml.RY(phi=angle, wires=[j])

            # Intra-block entanglement: apply a CNOT ladder on qubits 0 through 8
            for j in range(self.block_size - 1):
                qml.CNOT(wires=[j, j + 1])

            # Second RY rotation layer: apply on each qubit using the block's features
            for j in range(self.block_size):
                angle = beta * block[j]
                qml.RY(phi=angle, wires=[j])

        # Global entanglement: apply CZ gates in a ring topology
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Connect the last qubit back to the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
