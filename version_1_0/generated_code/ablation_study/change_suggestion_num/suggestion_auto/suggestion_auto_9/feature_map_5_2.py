import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Uniform Block Rotation with Star Entanglement Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced feature vector into equal blocks, each
    of which is assigned to a qubit. Within each block, the eight features are sequentially encoded
    by applying an RY rotation (with scaling factor alpha) followed immediately by an RZ rotation
    (with scaling factor beta). After local encoding, a star entanglement layer is implemented by
    entangling a designated central hub qubit with all the other qubits using controlled operations.

    The overall circuit is given by:
      |Φ(x)⟩ = U_star ( ⨂_{i=1}^{10} ∏_{j=1}^{8} [R_y(α * x_{8(i-1)+j}) R_z(β * x_{8(i-1)+j})] ) |0⟩^(⊗10),
    where U_star denotes the star entanglement operator linking a central hub qubit to all others.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0) -> None:
        """
        Initialize the Uniform Block Rotation with Star Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional feature vector will be split evenly among them.
            alpha (float, optional): Scaling factor for the RY rotations. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RZ rotations. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Uniform Block Rotation with Star Entanglement feature map.

        The circuit is constructed as follows:
          1. Divide the 80-dimensional feature vector into n_qubits blocks. For a 10-qubit simulator, each block
             contains 8 features.
          2. For each block (assigned to a qubit), sequentially apply, for each feature:
             - An RY rotation with angle = alpha * feature_value
             - An RZ rotation with angle = beta * feature_value
          3. Apply a star entanglement layer by selecting a central hub qubit (qubit 0) and applying a controlled
             operation (CNOT) from the hub to each of the other qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).

        Raises:
            ValueError: If the dimension of the input feature vector is not divisible by the number of qubits.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")
        
        block_size = input_dim // self.n_qubits

        # Local encoding: for each qubit, encode its corresponding block of features
        for qubit in range(self.n_qubits):
            block_start = qubit * block_size
            for j in range(block_size):
                feature_index = block_start + j
                # Apply RY rotation followed by RZ rotation for each feature
                angle_ry = self.alpha * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])
                angle_rz = self.beta * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[qubit])
                
        # Star entanglement: designate qubit 0 as the central hub and entangle it with all other qubits
        hub_qubit = 0
        for target_qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[hub_qubit, target_qubit])
