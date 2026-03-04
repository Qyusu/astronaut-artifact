import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimpleBlockRingFeatureMap(BaseFeatureMap):
    """
    Simple Block Ring Feature Map

    This feature map partitions an 80-dimensional normalized input vector into Q contiguous blocks, where Q is the number of qubits.
    Each block is exclusively assigned to a specific qubit such that each qubit encodes a block of features.
    On each qubit, the features are sequentially encoded using a fixed cyclic sequence of rotation gates:
    the first feature is encoded with an RZ rotation, the second with an RX rotation, and the third with an RY rotation, then the cycle repeats.

    After the local single-qubit encodings, a single nearest-neighbor entangling ring is applied through CNOT gates connecting
    each qubit to its adjacent neighbor (with wrap-around).

    The rotation angles are computed as theta = π * x, directly mapping normalized input features to a practical rotation angle range.

    Note:
        - The input vector x is expected to be 80-dimensional and normalized in [0, 1].
        - Qubits are assumed to be labeled from 0 to (n_qubits - 1).
    """
    
    def __init__(self, n_qubits: int, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Simple Block Ring Feature Map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit.
            rotation_scale (float, optional): Scale factor for the rotation angles (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Simple Block Ring Feature Map.
        
        The 80-dimensional input vector x (normalized in [0, 1]) is partitioned into n_qubits contiguous blocks.
        Each block is exclusively assigned to a qubit, and the block size is computed as:
            block_size = 80 / n_qubits.
        For each qubit q, the block features are encoded in the following cyclic sequence:
            - For the first feature (j=1 modulo 3) apply an RZ rotation,
            - for the second (j=2 modulo 3) apply an RX rotation,
            - for the third (j=0 modulo 3) apply an RY rotation.
        The rotation angle for each feature is computed as theta = rotation_scale * x[feature_index].
        
        After encoding all the features, a ring entangling layer is implemented using CNOT gates that connect each qubit
        to its successive neighbor, with the last qubit connected back to the first qubit.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        num_features: int = x.shape[0]  # Expected to be 80
        block_size: int = num_features // self.n_qubits  # e.g., 80/10 = 8 features per qubit
        
        # ---------------------------------------------------------------------
        # 1. Single-Qubit Feature Encoding Per Block
        # ---------------------------------------------------------------------
        # Process each qubit with its corresponding block of features
        for qubit in range(self.n_qubits):
            # Calculate the start and end indices for the block assigned to the current qubit
            start_index: int = qubit * block_size
            end_index: int = start_index + block_size
            
            # Encode each feature in the block using a fixed cyclic rotation sequence
            for j, feature in enumerate(x[start_index:end_index]):
                theta: float = self.rotation_scale * feature
                # Determine rotation gate based on cyclic order: RZ, RX, then RY
                cycle_position: int = (j + 1) % 3  # Using 1-indexing for cycle determination
                if cycle_position == 1:
                    qml.RZ(phi=theta, wires=[qubit])
                elif cycle_position == 2:
                    qml.RX(phi=theta, wires=[qubit])
                elif cycle_position == 0:
                    qml.RY(phi=theta, wires=[qubit])
        
        # ---------------------------------------------------------------------
        # 2. Nearest-Neighbor (Ring) Entanglement
        # ---------------------------------------------------------------------
        # Apply CNOT gates in a ring configuration: each qubit controls the next qubit
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
