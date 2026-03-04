import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Double Sub-Block Encoding with Uniform Cyclic Entanglement Feature Map.

    In this design, an 80-dimensional feature vector is evenly allocated over the available qubits.
    For a 10-qubit simulator, each qubit receives 8 features, which are further divided into two sub-blocks
    of 4 features each. In each sub-block, the encoding process applies a sequence of fixed-angle rotations:
    an RZ rotation (scaled by beta) followed by an RY rotation (scaled by alpha) for each feature.
    After local encoding on every qubit, a cyclic ring entanglement layer is applied by performing CNOT
    operations between each qubit and its adjacent neighbor, with the last qubit entangled with the first,
    forming a closed loop. This creates a uniform cyclic entanglement that amplifies local correlations and
    enhances the discriminative power of the encoded features.
    
    The overall circuit can be expressed as:
      |Φ(x)⟩ = E_ring ⨂_{i=1}^{N} [ (∏_{j=1}^{sub_size} R_z(β * x_{block_start+j}) R_y(α * x_{block_start+j}))
                                  (∏_{k=sub_size+1}^{2*sub_size} R_z(β * x_{block_start+k}) R_y(α * x_{block_start+k})) ] |0⟩^(⊗N)
    where N is the number of qubits, sub_size is half the number of features allocated per qubit, and
    E_ring denotes the cyclic ring entanglement operator implemented with CNOT gates.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0) -> None:
        """
        Initialize the Double Sub-Block Encoding with Uniform Cyclic Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The input features will be evenly allocated among these qubits.
            alpha (float, optional): Scaling factor for the RY rotations. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RZ rotations. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Double Sub-Block Encoding with Uniform Cyclic Entanglement feature map.

        The circuit is constructed as follows:
          1. The 80-dimensional input feature vector is divided evenly among the qubits. For a 10-qubit
             simulator, each qubit receives 8 features.
          2. Each qubit's block of features is split into two equal sub-blocks. For each sub-block (of 4 features):
             - An RZ rotation is applied with angle beta * feature_value.
             - Followed by an RY rotation with angle alpha * feature_value.
          3. After encoding the features on all qubits, a cyclic ring entanglement layer is applied.
             A CNOT gate is applied between each qubit and the next in a cyclic manner, connecting the last qubit
             back to the first.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).

        Raises:
            ValueError: If the input feature vector cannot be evenly divided among the qubits into 2 equal sub-blocks.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits
        if block_size % 2 != 0:
            raise ValueError(f"Each qubit's feature block of size {block_size} cannot be evenly split into two sub-blocks.")

        sub_block_size = block_size // 2

        # Local encoding: for each qubit, encode its corresponding block of features
        for qubit in range(self.n_qubits):
            block_start = qubit * block_size
            # First sub-block encoding (features 1 to sub_block_size)
            for j in range(sub_block_size):
                feature_index = block_start + j
                angle_rz = self.beta * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[qubit])
                angle_ry = self.alpha * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])

            # Second sub-block encoding (features sub_block_size+1 to block_size)
            for j in range(sub_block_size, block_size):
                feature_index = block_start + j
                angle_rz = self.beta * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[qubit])
                angle_ry = self.alpha * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])

        # Cyclic ring entanglement: connect each qubit to the next, with the last qubit connected to the first
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
