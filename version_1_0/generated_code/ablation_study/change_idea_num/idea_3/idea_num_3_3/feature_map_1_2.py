import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class GlobalInterferometerFeatureMap(BaseFeatureMap):
    """Global Interferometer Feature Map class.
    
    This feature map uses the full 80-dimensional input vector to compute rotation angles for each qubit
    via two fixed non-trainable linear transformations. For each qubit i, a dot product between a fixed row
    vector A_i (from matrix A) and the input vector is used to determine the angle for an R_Y rotation,
    while a similar dot product with a fixed row vector B_i (from matrix B) produces the angle for an R_Z rotation.
    After these parallel rotations, a global entanglement layer is applied: first, Hadamard gates are applied
    to all qubits, and then a network of CNOTs entangles each pair of qubits, promoting global interference
    among the amplitudes of the quantum state.
    
    Attributes:
        n_qubits (int): Number of qubits in the circuit (default 10).
        A (np.ndarray): Fixed non-trainable matrix of shape (n_qubits, 80) for computing R_Y rotation angles.
        B (np.ndarray): Fixed non-trainable matrix of shape (n_qubits, 80) for computing R_Z rotation angles.
    
    Formula:
        |Φ(x)⟩ = U_ent (⊗_i R_Z(B_i · x) R_Y(A_i · x)) |0⟩^(⊗n),
    where U_ent is the global entanglement unitary (Hadamard + network of CNOTs).
    """

    def __init__(self, n_qubits: int = 10, A: np.ndarray = None, B: np.ndarray = None) -> None:
        """Initialize the Global Interferometer Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            A (np.ndarray): A fixed matrix of shape (n_qubits, 80) used for R_Y rotations. If None, a default matrix is created.
            B (np.ndarray): A fixed matrix of shape (n_qubits, 80) used for R_Z rotations. If None, a default matrix is created.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Initialize default matrices A and B if not provided.
        # Here we create deterministic matrices where each row is a linearly spaced vector.
        # For A: each row i is linearly spaced from i to i+1 over 80 values.
        # For B: each row i is linearly spaced from i+1 to i+2 over 80 values.
        if A is None:
            self.A: np.ndarray = np.array([np.linspace(i, i + 1, 80) for i in range(self.n_qubits)])
        else:
            self.A = A

        if B is None:
            self.B: np.ndarray = np.array([np.linspace(i + 1, i + 2, 80) for i in range(self.n_qubits)])
        else:
            self.B = B

        # Validate the matrices' shapes
        expected_shape = (self.n_qubits, 80)
        if self.A.shape != expected_shape:
            raise ValueError(f"Matrix A must have shape {expected_shape}, but got {self.A.shape}")
        if self.B.shape != expected_shape:
            raise ValueError(f"Matrix B must have shape {expected_shape}, but got {self.B.shape}")

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of Global Interferometer Feature Map.
        
        The 80-dimensional input vector is used to compute rotation angles for each qubit via fixed linear maps A and B.
        Each qubit i is rotated by R_Y with angle (A_i · x) and R_Z with angle (B_i · x).
        Then, a global entanglement layer is applied by first applying Hadamard gates to all qubits
        and subsequently entangling every pair of qubits using CNOT gates.
        
        Args:
            x (np.ndarray): Input data sample, expected shape is (80,).
        """
        # Validate input length
        if x.shape[0] != 80:
            raise ValueError(f"Input sample must be of length 80, but got {x.shape[0]}")

        # Apply the local rotations computed from the fixed linear maps A and B
        for i in range(self.n_qubits):
            angle_y: float = float(np.dot(self.A[i], x))
            angle_z: float = float(np.dot(self.B[i], x))
            qml.RY(phi=angle_y, wires=[i])
            qml.RZ(phi=angle_z, wires=[i])

        # Global entanglement layer
        # Step 1: Apply Hadamard gates to all qubits
        for i in range(self.n_qubits):
            qml.Hadamard(wires=[i])

        # Step 2: Apply a network of CNOT gates to entangle all pairs of qubits
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CNOT(wires=[control, target])
