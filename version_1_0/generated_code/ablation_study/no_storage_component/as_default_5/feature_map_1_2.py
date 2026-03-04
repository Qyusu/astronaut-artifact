import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Global Interferometric Map feature map.

    This feature map encodes an 80-dimensional input using a fixed, non-trainable linear mapping defined by a predetermined matrix A.
    Each qubit undergoes an Rz rotation with an angle given by a weighted sum of all 80 input features.
    The circuit starts with Hadamard gates on all qubits to establish a uniform superposition, then applies a layered procedure in which
    each layer consists of Rz rotations followed by a fully connected entanglement layer using Controlled-Z (CZ) gates.
    Finally, Hadamard gates are applied again at the end. This results in a quantum state that can be used to compute
    a quantum kernel of the form |<Φ(x)|Φ(x')>|².
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, mapping_matrix: np.ndarray = None) -> None:
        """Initialize the Global Interferometric Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            mapping_matrix (np.ndarray, optional): A fixed linear mapping matrix A of shape (n_qubits, 80) used to compute
                the rotation angles for each qubit as a weighted sum of input features. If None, defaults to a matrix of ones.
                Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.L: int = L
        
        # Initialize mapping matrix A
        if mapping_matrix is None:
            self.mapping_matrix: np.ndarray = np.ones((self.n_qubits, 80))
        else:
            if mapping_matrix.shape != (self.n_qubits, 80):
                raise ValueError("mapping_matrix must have shape (n_qubits, 80)")
            self.mapping_matrix = mapping_matrix

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Global Interferometric Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is encoded in the following steps:
          1. Apply Hadamard gates on all qubits to create a uniform superposition.
          2. For each of L layers:
             a. Apply an Rz rotation to each qubit where the rotation angle is given by a weighted sum
                of all 80 features using the mapping matrix A, i.e., angle_i = sum_{j=0}^{79} A[i, j] * x[j].
             b. Apply a fully connected entanglement layer by implementing CZ gates between every unique pair of qubits.
          3. Apply Hadamard gates on all qubits at the end of the circuit.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Step 1: Apply initial Hadamard gates to all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=qubit)

        # Step 2: Repeat the layered encoding procedure L times
        for layer in range(self.L):
            # 2a: Apply Rz rotations for each qubit using the weighted sum of input features
            for qubit in range(self.n_qubits):
                angle: float = 0.0
                for j in range(80):
                    angle += self.mapping_matrix[qubit, j] * x[j]
                qml.RZ(phi=angle, wires=qubit)
            
            # 2b: Apply fully connected entanglement using CZ gates
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # Step 3: Apply final Hadamard gates to all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=qubit)
