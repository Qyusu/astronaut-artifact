import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Two-Sub-Block Encoding with Optimized Scaling and Shallow Star Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input across n_qubits qubits. For a 10-qubit simulator,
    each qubit is allocated 8 features. These 8 features are divided into two equal sub-blocks (each with 4 features).
    In each sub-block, features are assumed to be dynamically ordered offline based on statistical metrics such as
    correlation and variance. Each feature is encoded with an RY rotation followed by an RZ rotation using fixed
    global scaling parameters alpha and beta, optimized via noise model simulations.

    After local encoding, the circuit applies a two-stage entanglement scheme:
      1. A shallow cyclic ring entanglement layer using CNOT gates connecting each qubit to its adjacent neighbor
         (with periodic boundary conditions).
      2. A shallow star entanglement layer in which a central hub qubit is connected via CNOT gates to all other qubits,
         thereby integrating global feature interactions.

    The entire procedure is repeated L times, making this a linear, non-trainable feature map ideal for QSVM-based
    classification under noisy hardware conditions.
    """

    def __init__(self, n_qubits: int, 
                 alpha: float = 1.0, beta: float = 1.0, 
                 L: int = 1, hub_qubit: int = 0) -> None:
        """
        Initialize the Dynamic Two-Sub-Block Encoding with Optimized Scaling and Shallow Star Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input is assumed to be evenly distributed among them.
            alpha (float, optional): Global scaling parameter for the RY rotations. Defaults to 1.0.
            beta (float, optional): Global scaling parameter for the RZ rotations. Defaults to 1.0.
            L (int, optional): Number of repeated layers of encoding and entanglement. Defaults to 1.
            hub_qubit (int, optional): The central hub qubit used for star entanglement. Defaults to 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.L: int = L
        self.hub_qubit: int = hub_qubit

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dynamic Two-Sub-Block Encoding with Optimized Scaling and Shallow Star Entanglement.

        The procedure is as follows:
          1. Divide the input 80-dimensional feature vector evenly among n_qubits qubits.
          2. For each qubit, partition its block of features into two equal sub-blocks.
             - For each feature in a sub-block, apply an RY rotation (with angle = alpha * x_feature) followed by an RZ rotation (with angle = beta * x_feature).
             - The ordering within each sub-block is assumed to be determined offline based on significance metrics.
          3. Apply a shallow cyclic ring entanglement layer using CNOT gates to connect each qubit to its neighbor in a closed loop.
          4. Apply a shallow star entanglement layer where a central hub qubit is entangled via CNOT gates with all other qubits.
          5. Repeat the entire encoding-entanglement procedure L times.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).

        Raises:
            ValueError: If the input dimension is not divisible by the number of qubits or if the block size is not even.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits
        if block_size % 2 != 0:
            raise ValueError(f"Block size {block_size} is not even. Each qubit requires an even number of features for two equal sub-blocks.")

        # Determine the size of each sub-block
        sub_block_size = block_size // 2

        # Repeat the encoding and entanglement layers L times
        for layer in range(self.L):
            # Local encoding for each qubit
            for qubit in range(self.n_qubits):
                block_start = qubit * block_size
                
                # First sub-block encoding (T_{i,1}): first half of the block
                for i in range(sub_block_size):
                    feature_idx = block_start + i
                    angle_ry = self.alpha * x[feature_idx]
                    angle_rz = self.beta * x[feature_idx]
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RZ(phi=angle_rz, wires=[qubit])

                # Second sub-block encoding (T_{i,2}): second half of the block
                for i in range(sub_block_size, block_size):
                    feature_idx = block_start + i
                    angle_ry = self.alpha * x[feature_idx]
                    angle_rz = self.beta * x[feature_idx]
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Entanglement Layers
            
            # 1. Shallow cyclic ring entanglement: Connect each qubit with its immediate neighbor in a closed loop
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
            
            # 2. Shallow star entanglement: Connect a central hub qubit to all other qubits
            for qubit in range(self.n_qubits):
                if qubit != self.hub_qubit:
                    qml.CNOT(wires=[self.hub_qubit, qubit])
