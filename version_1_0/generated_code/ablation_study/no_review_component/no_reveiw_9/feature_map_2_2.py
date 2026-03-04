import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Multi-Layer Global Linear Reuploading with Ladder-Enhanced Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced MNIST vector by reuploading global information in multiple
    layers. For each layer, a fixed 10×80 weight matrix is used to compute rotation angles for each of the 10 qubits.
    For the i-th qubit in the l-th layer, the rotation angle φ is determined as the inner product of the i-th row of
    the weight matrix and the input vector. Each qubit is rotated using RY followed by RZ with the computed angle.
    After the rotations, a ladder-enhanced entanglement layer is applied using sequential CNOT gates between adjacent
    qubits with an additional closing CNOT connecting the last qubit back to the first, thereby forming a closed loop.
    The entire process is repeated for L layers, reinforcing global feature interactions in a non-trainable fashion.
    """

    def __init__(self, n_qubits: int, reps: int = 2, weight_matrices: np.ndarray = None) -> None:
        """Initialize the Multi-Layer Global Linear Reuploading with Ladder-Enhanced Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of n_qubits, it is intended to be used
                            with 10 qubits for an 80-dimensional input.
            reps (int, optional): Number of layers (L) to apply. Defaults to 2.
            weight_matrices (np.ndarray, optional): A fixed weight tensor of shape (L, n_qubits, 80) used to compute
                                                      rotation angles. If not provided, a default weight matrix is generated
                                                      where each row for the i-th qubit is filled with 0.1*(i+1).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        
        # If no weight matrices are provided, create a default tensor of shape (reps, n_qubits, 80)
        # where for each layer l and qubit i, the weights are a constant 0.1*(i+1) for all 80 input features.
        if weight_matrices is None:
            default_row = 0.1 * np.arange(1, n_qubits + 1).reshape(n_qubits, 1)  # Shape: (n_qubits, 1)
            default_matrix = np.tile(default_row, (1, 80))  # Shape: (n_qubits, 80)
            self.weight_matrices: np.ndarray = np.tile(default_matrix, (reps, 1, 1))  # Shape: (reps, n_qubits, 80)
        else:
            self.weight_matrices = weight_matrices

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        For each layer l, the rotation angle for qubit i is computed as the inner product of the i-th row of the fixed
        weight matrix (of shape 10×80) with the 80-dimensional input vector x. Each qubit is then rotated with RY followed
        by RZ using the computed angle. Following the rotations, a ladder-enhanced entanglement layer is applied
        by sequentially connecting adjacent qubits with CNOT gates and closing the loop between the last and first qubits.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must be of length 80, but got {x.shape[0]}.")
        
        # Iterate over the L layers
        for l in range(self.reps):
            # Global linear reuploading: compute rotation angles using the fixed weight matrix for this layer
            for i in range(self.n_qubits):
                # Calculate the rotation angle as the dot product of the i-th row of the weight matrix with x
                angle = np.dot(self.weight_matrices[l, i], x)
                # Apply RY and then RZ rotations on qubit i with the computed angle
                qml.RY(phi=angle, wires=[i])
                qml.RZ(phi=angle, wires=[i])
            
            # Ladder-enhanced entanglement layer
            # Sequentially connect qubits with CNOTs: qubit 0 -> 1, 1 -> 2, ..., (n_qubits-2) -> (n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            # Closing entanglement: Connect the last qubit back to the first qubit
            qml.CNOT(wires=[self.n_qubits - 1, 0])
