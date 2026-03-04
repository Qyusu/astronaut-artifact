import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Multi-Layer Block Rotation with Hybrid Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced MNIST vector by partitioning it into 10 groups of 8 features.
    Each group is mapped to one qubit and undergoes a predetermined sequence of Rz and Ry rotations parameterized by
    fixed scaling constants (alpha and beta). Immediately after local rotations, two entanglement layers are applied:
    a ring entanglement layer connecting adjacent qubits in a cyclic pattern, and a cross entanglement layer
    connecting each qubit with the one two indices ahead (modulo the number of qubits). The entire block is repeated
    'reps' times to enhance kernel separability while keeping the circuit depth low.
    """

    def __init__(self, n_qubits: int, reps: int = 2, alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Enhanced Multi-Layer Block Rotation with Hybrid Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input divided into groups of 8, n_qubits should be 10.
            reps (int, optional): Number of repetition blocks (L). Defaults to 2.
            alpha (np.ndarray, optional): 1D array of scaling constants for Rz rotations (length should be 8). 
                                          Defaults to np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).
            beta (np.ndarray, optional): 1D array of scaling constants for Ry rotations (length should be 8). 
                                         Defaults to np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

        # Set default scaling constants for the rotation angles if not provided
        if alpha is None:
            self.alpha: np.ndarray = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        else:
            self.alpha = np.array(alpha)
        if beta is None:
            self.beta: np.ndarray = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
        else:
            self.beta = np.array(beta)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.
        
        The input data x (an 80-dimensional vector from PCA on MNIST) is partitioned into 10 groups, each containing 8 features.
        For each qubit, a series of Rz and Ry rotations are applied with rotation angles given by fixed linear functions
        of the input features. This is followed by a two-stage entanglement process: a ring entanglement layer using CNOT gates
        between adjacent qubits (cyclically) and a cross entanglement layer using CNOT gates connecting each qubit with the
        qubit two positions ahead modulo n_qubits. The entire block is repeated 'reps' times to deepen the encoded correlations.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        group_size = len(self.alpha)  # Expected to be 8 features per qubit
        if x.shape[0] != self.n_qubits * group_size:
            raise ValueError(f"Input data must be of length {self.n_qubits * group_size}, but got {x.shape[0]}.")

        # Repeat the block 'reps' times
        for rep in range(self.reps):
            # Apply local rotations on each qubit using its corresponding 8-dimensional feature group
            for qubit in range(self.n_qubits):
                start_idx = qubit * group_size
                for j in range(group_size):
                    # Compute rotation angles as fixed linear functions of the input features
                    angle_rz = self.alpha[j] * x[start_idx + j]
                    angle_ry = self.beta[j] * x[start_idx + j]
                    qml.RZ(phi=angle_rz, wires=[qubit])
                    qml.RY(phi=angle_ry, wires=[qubit])
            
            # Ring entanglement layer: Connect each qubit to its adjacent neighbor in a cyclic fashion
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Cross entanglement layer: Connect each qubit with the qubit two positions ahead (mod n_qubits)
            for i in range(self.n_qubits):
                next_qubit = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
