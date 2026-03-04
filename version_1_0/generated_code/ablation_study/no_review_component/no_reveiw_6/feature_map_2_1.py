import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed can be added below


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Dual-Entanglement Linear Rotation Map feature map.

    This feature map encodes 80-dimensional normalized data by dividing it into
    blocks of features and sequentially applying two rounds of single-qubit rotations
    (using RX and RZ with angles set to π times the feature value), interleaved with
    local and global entanglement layers based on CNOT gates. 

    Within each block of size n_qubits, the following operations are performed:
      1. First embedding: for each qubit, RX and RZ rotations are applied using the
         corresponding feature value multiplied by π.
      2. Local entanglement: a circular pattern of CNOT gates connecting each qubit
         to its nearest neighbor (with wrapping around) is applied.
      3. Second embedding: the same set of rotations is applied again to re-upload the 
         block features.
      4. Global entanglement: an all-to-all connectivity is established via CNOT gates
         between every pair of qubits.

    The circuit consists of 8 such blocks (assuming input vector dimension 80 and n_qubits=10), 
    thereby enriching feature representation through dual embedding and fully correlated entanglement.

    Note: The design assumes that the input length is a multiple of the number of qubits. 
    For the use case provided, the circuit is executed on a 10-qubit simulator with input of size 80.
    
    Args:
        BaseFeatureMap: Base class for quantum feature maps.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Enhanced Dual-Entanglement Linear Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits (should divide the input feature dimension).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        The input data x (of shape (80,)) is divided into blocks of size n_qubits.
        Within each block, two rounds of single-qubit RX and RZ rotations (with rotation angles 
        set as π times the feature value) are applied, interleaved with a local entanglement layer 
        (circular CNOT connectivity) and a global entanglement layer (all-to-all CNOT connectivity).

        Args:
            x (np.ndarray): Input data sample with shape (80,); each value is normalized to [0, 1].
        """
        # Verify that the input dimension is a multiple of the number of qubits
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of the number of qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        # Loop over each block of features
        for block in range(n_blocks):
            # Extract features for the current block
            block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]

            # First embedding: apply RX and RZ rotations for each qubit
            for qubit in range(self.n_qubits):
                angle: float = np.pi * float(block_features[qubit])
                qml.RX(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

            # Local entanglement layer: apply circular CNOT gates connecting each qubit to its neighbor
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Second embedding: re-upload the same block features via RX and RZ rotations
            for qubit in range(self.n_qubits):
                angle: float = np.pi * float(block_features[qubit])
                qml.RX(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

            # Global entanglement layer: apply all-to-all CNOT gates among qubits
            for qubit in range(self.n_qubits):
                for target in range(qubit + 1, self.n_qubits):
                    qml.CNOT(wires=[qubit, target])
