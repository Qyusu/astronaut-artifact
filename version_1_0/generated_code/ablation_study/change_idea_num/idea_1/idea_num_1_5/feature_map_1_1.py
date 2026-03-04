import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class GlobalLinearEntangledFeatureMap(BaseFeatureMap):
    """Global Linear Entangled Feature Map.

    This feature map linearly transforms an 80-dimensional input (PCA-reduced MNIST data) into rotation angles
    for each qubit via fixed coefficients, then applies RY gates to encode the data into quantum states.
    A ring entanglement using CNOT gates is applied to mix the encoded features globally.
    Optionally, a secondary layer using RZ rotations and an additional entangling block can be applied to deepen the mapping.

    For each qubit i, the rotation angle is computed as:
        theta_i(x) = sum_{j=1}^{80} c_{ij} * x_j
    and the circuit prepares the state:
        |Φ(x)⟩ = U_entangling ( ⨂_{i=1}^n RY(theta_i(x)) ) |0⟩^(⊗n)
    with U_entangling implementing a ring of CNOT gates. Optionally, an extra layer with RZ rotations may be applied.

    Args:
        n_qubits (int): Number of qubits. Default is 10.
        use_additional_rz (bool): Whether to include an extra RZ rotation layer with a secondary entanglement block. Default is False.
        coeff_scaling (float): Scaling factor for the RY coefficient matrix. Default is 1.0.
        coeff_matrix (np.ndarray): Fixed coefficient matrix for RY rotations. If None, a default sine-based matrix is generated.
        coeff_scaling_rz (float): Scaling factor for the RZ coefficient matrix. Default is 1.0.
        coeff_matrix_rz (np.ndarray): Fixed coefficient matrix for RZ rotations. If None and use_additional_rz is True, a default cosine-based matrix is generated.
    """

    def __init__(self, n_qubits: int = 10, 
                 use_additional_rz: bool = False, 
                 coeff_scaling: float = 1.0, 
                 coeff_matrix: np.ndarray = None, 
                 coeff_scaling_rz: float = 1.0, 
                 coeff_matrix_rz: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.use_additional_rz: bool = use_additional_rz

        # Initialize the coefficient matrix for RY rotations.
        # This matrix has shape (n_qubits, 80) and is generated using a scaled sine basis.
        if coeff_matrix is None:
            # Create a matrix where each element is: coeff_matrix[i,j] = coeff_scaling * sin((i+1)*(j+1)*pi/81)
            self.coeff_matrix: np.ndarray = coeff_scaling * np.sin(
                np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81
            )
        else:
            self.coeff_matrix: np.ndarray = coeff_matrix

        # Initialize the coefficient matrix for the optional RZ rotations.
        if self.use_additional_rz:
            if coeff_matrix_rz is None:
                # Create a cosine-based coefficient matrix for the RZ layer with shape (n_qubits, 80).
                self.coeff_matrix_rz: np.ndarray = coeff_scaling_rz * np.cos(
                    np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81
                )
            else:
                self.coeff_matrix_rz: np.ndarray = coeff_matrix_rz

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Global Linear Entangled Feature Map.
        
        The input x is an 80-dimensional vector with normalized values. For each qubit i, a rotation angle theta_i
        is computed as a linear combination of the input features using a fixed coefficient matrix.
        The qubit is then rotated about the Y axis by theta_i. A ring of CNOT gates is then applied to entangle the qubits.
        Optionally, if the additional RZ layer is enabled, a secondary encoding via RZ rotations and a second entangling
        block is added.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        
        # First encoding layer: RY rotations with linearly computed angles.
        for i in range(self.n_qubits):
            theta: float = float(np.dot(self.coeff_matrix[i, :], x))
            qml.RY(phi=theta, wires=[i])
        
        # Entanglement layer: apply a ring of CNOT gates.
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        # Complete the ring by connecting the last qubit to the first.
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Optional additional layer with RZ rotations and a second entangling block.
        if self.use_additional_rz:
            for i in range(self.n_qubits):
                rz_angle: float = float(np.dot(self.coeff_matrix_rz[i, :], x))
                qml.RZ(phi=rz_angle, wires=[i])
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
