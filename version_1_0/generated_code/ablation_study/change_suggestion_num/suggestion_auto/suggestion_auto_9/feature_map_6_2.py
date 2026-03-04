import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Uniform Block Rotation with Simplified Cyclic Ring Entanglement Feature Map.

    In this design, the entire 80-dimensional input is partitioned into equal blocks so that each qubit
    receives a distinct set of features. For a 10-qubit simulator, the input is divided into 10 blocks of 8 features each.
    The features in each block are encoded sequentially in their natural order using rotations:
    an RZ gate is applied with an angle proportional to beta multiplied by the feature value,
    followed by an RY gate with an angle proportional to alpha multiplied by the feature value.
    After local encoding on every qubit, a simplified cyclic ring entanglement layer is applied
    via CNOT operations connecting each qubit to its adjacent neighbor in a closed loop.
    This design leverages fixed, non-trainable rotations and a single entanglement layer to maintain
    circuit simplicity and robustness for QSVM classification on NISQ hardware.

    The quantum circuit follows the formula:
      |Φ(x)⟩ = ( E_ring ⨂_{i=1}^{N} ∏_{j=1}^{block_size} RZ(β * x_{block_start+j}) RY(α * x_{block_start+j}) ) |0⟩^{⊗N}
    where N is the number of qubits, block_size is the number of features per qubit (8 for a 10-qubit simulator),
    and E_ring denotes the cyclic ring entanglement layer implemented with CNOT gates.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0) -> None:
        """
        Initialize the Uniform Block Rotation with Simplified Cyclic Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits to encode the data.
            alpha (float, optional): Scaling factor for the RY rotations. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RZ rotations. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Uniform Block Rotation with Simplified Cyclic Ring Entanglement feature map.

        The circuit is constructed as follows:
          1. The 80-dimensional input feature vector is evenly partitioned into blocks, with each block
             containing the features for one qubit. For a 10-qubit simulator, each block contains 8 features.
          2. For each block corresponding to a qubit, the features are encoded sequentially:
             - An RZ rotation is applied with angle = beta * feature_value.
             - Followed by an RY rotation with angle = alpha * feature_value.
          3. After encoding the features on all qubits, a cyclic entanglement layer is applied.
             A CNOT gate is performed between each qubit and its neighbor, with the last qubit
             connected to the first, forming a closed loop.

        Args:
            x (np.ndarray): An 80-dimensional input feature vector.

        Raises:
            ValueError: If the input feature vector size is not divisible by the number of qubits.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input feature dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")

        block_size = input_dim // self.n_qubits

        # Local encoding for each qubit
        for qubit in range(self.n_qubits):
            block_start = qubit * block_size
            for j in range(block_size):
                feature_index = block_start + j
                # Apply RZ followed by RY for each feature in the block
                angle_rz = self.beta * x[feature_index]
                qml.RZ(phi=angle_rz, wires=[qubit])
                angle_ry = self.alpha * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])

        # Simplified cyclic ring entanglement layer using CNOT gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
