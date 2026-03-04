import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class ModularMultiRotationFeatureMap(BaseFeatureMap):
    """Modular Multi-Rotation with Pairwise Entanglement feature map class.
    
    This feature map partitions an 80-dimensional input vector into blocks of 8 features per qubit (for 10 qubits).
    For each qubit, it applies a series of eight rotations: alternating RY and RZ rotations where the rotation angle
    is computed as a fixed scaling factor alpha times the corresponding feature value. After encoding the local features,
    a primary entanglement layer is applied using a ring of CNOT gates connecting each qubit j to qubit (j+1) mod n_qubits.
    Optionally, a secondary entanglement layer can be applied, connecting qubit j to qubit (j+2) mod n_qubits for enhanced
    global feature mixing.
    
    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        alpha (float): Scaling factor applied to each feature to determine rotation angles (default is 1.0).
        secondary_entanglement (bool): Whether to apply the secondary entanglement layer (default is True).
    """
    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, secondary_entanglement: bool = True) -> None:
        """Initialize the Modular Multi-Rotation with Pairwise Entanglement feature map class.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha (float): Scaling factor for rotation angles. Default is 1.0.
            secondary_entanglement (bool): Flag to include secondary entanglement layer. Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.secondary_entanglement: bool = secondary_entanglement
        self.rotations_per_qubit: int = 8  # Fixed number of rotations (features) per qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is an 80-dimensional vector partitioned into 10 blocks of 8 features.
        For each qubit, an ordered series of eight rotations (RY for odd-indexed and RZ for even-indexed rotations) is applied.
        After local encoding, a primary ring of CNOT entanglement and an optional secondary entanglement layer are applied.
        
        Args:
            x (np.ndarray): Input data; expected shape is (n_qubits*8,), typically (80,).
        """
        # Validate input length
        expected_length = self.n_qubits * self.rotations_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Local encoding: Apply 8 rotations per qubit using corresponding features
        for qubit in range(self.n_qubits):
            block_start = qubit * self.rotations_per_qubit
            for k in range(self.rotations_per_qubit):
                feature_val = x[block_start + k]
                angle = self.alpha * feature_val
                # In the mathematical formulation, rotation type depends on the index (1-indexed):
                # odd index -> RY, even index -> RZ. Adjusting for 0-index: if (k+1) is odd use RY, else RZ.
                if (k + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Primary entanglement layer: ring of CNOT gates connecting qubit j with qubit (j+1) modulo n_qubits
        for j in range(self.n_qubits):
            target = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, target])
        
        # Optional secondary entanglement layer: connect qubit j with qubit (j+2) modulo n_qubits
        if self.secondary_entanglement:
            for j in range(self.n_qubits):
                target = (j + 2) % self.n_qubits
                qml.CNOT(wires=[j, target])
