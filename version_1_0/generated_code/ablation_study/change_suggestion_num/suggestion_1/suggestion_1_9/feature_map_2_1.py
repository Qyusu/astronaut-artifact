import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedBlockRotationSkipEntFeatureMap(BaseFeatureMap):
    """Enhanced Block-Rotation with Skip-Neighbor Entanglement feature map.

    This feature map divides the 80-dimensional PCA-reduced input into non-overlapping blocks,
    with each block assigned to a dedicated qubit. For every block, a series of local rotations
    (first RY then RZ) are applied, with rotation angles determined by fixed scaling constants
    (alpha and beta). After the local rotations, a two-tier entanglement strategy is employed:
    a ring entanglement layer (using CNOTs between neighboring qubits) and a skip entanglement layer
    (using CNOTs connecting each qubit to the qubit two positions ahead, modulo the number of qubits).
    This sequence is repeated for L layers to enhance the kernel expressivity while mitigating noise.

    Args:
        n_qubits (int): Number of qubits. The input dimension (80) should be divisible by this number.
        L (int, optional): Number of repeated encoding-entanglement layers. Default is 1.
        alpha (float, optional): Scaling constant for the RY rotations. Default is 0.5.
        beta (float, optional): Scaling constant for the RZ rotations. Default is 0.3.
    """

    def __init__(self, n_qubits: int, L: int = 1, alpha: float = 0.5, beta: float = 0.3) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.L: int = L
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the enhanced block-rotation with skip-neighbor entanglement.

        The circuit first divides the input vector (of length 80) into equal-size blocks (one per qubit).
        For each feature in a block, an RY gate is applied followed by an RZ gate with angles computed
        as alpha * x and beta * x, respectively. Subsequently, entanglement layers are applied:
        a cyclic ring of CNOT gates between immediate neighbors and a skip-layer connecting each qubit
        to the one two positions ahead (mod n_qubits). This entire encoding-entanglement structure
        is repeated L times.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Ensure the input dimension is compatible with the number of qubits.
        if len(x) % self.n_qubits != 0:
            raise ValueError("Length of input x must be divisible by the number of qubits.")
        block_size: int = len(x) // self.n_qubits

        # Repeat the encoding and entanglement sequence for L layers.
        for _ in range(self.L):
            # Apply local rotations on each qubit using its corresponding block of features.
            for q in range(self.n_qubits):
                start: int = q * block_size
                end: int = (q + 1) * block_size
                block: np.ndarray = x[start:end]
                # Apply RY and then RZ for each feature in the block.
                for feature in block:
                    qml.RY(phi=self.alpha * feature, wires=[q])
                    qml.RZ(phi=self.beta * feature, wires=[q])
            
            # Entanglement layers
            # Ring entanglement: Connect each qubit to its immediate neighbor in a cyclic manner.
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Skip entanglement: Connect each qubit to the qubit two positions ahead (modulo n_qubits).
            for q in range(self.n_qubits):
                target: int = (q + 2) % self.n_qubits
                qml.CNOT(wires=[q, target])
