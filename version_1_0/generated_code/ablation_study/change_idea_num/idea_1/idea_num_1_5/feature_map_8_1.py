import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedFixedScaleTripleBasisFeatureMap(BaseFeatureMap):
    """Simplified Fixed-Scale Triple-Basis Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state using fixed, non-trainable operations.
    The encoding is performed in three stages using fixed linear transformations with structured circulant matrices
    A, B, and C. A single scaling constant (gamma) uniformly scales the rotation angles for all layers. 
    The circuit applies an RY rotation layer, followed by a lightweight uniform entanglement (nearest-neighbor CNOT ring),
    then an RZ rotation layer, a fixed-threshold correlation-guided entanglement block, and finally an RX rotation layer
    finished with an additional uniform entanglement layer.

    For each qubit i:
      θ^(1)_i(x) = γ * ∑_{j=1}^{80} A_{ij} x_j   --> Applied via RY
      θ^(2)_i(x) = γ * ∑_{j=1}^{80} B_{ij} x_j   --> Applied via RZ
      θ^(3)_i(x) = γ * ∑_{j=1}^{80} C_{ij} x_j   --> Applied via RX

    The overall circuit is:
      |Φ(x)⟩ = U_uni2 [ ⨂_{i=1}^n RX(θ^(3)_i(x)) ]
                U_fixed [ applies fixed-threshold, correlation-guided entanglement ]
                U_uni1 [ ⨂_{i=1}^n RZ(θ^(2)_i(x)) ]
                [ ⨂_{i=1}^n RY(θ^(1)_i(x)) ] |0⟩^(⊗n)

    Args:
        n_qubits (int): Number of qubits (default: 10).
        gamma (float): Fixed scaling constant for all rotation angles (default: 1.0).
        matrix_A (np.ndarray): Structured circulant matrix for RY rotations with shape (n_qubits, 80).
                               If None, a default circulant matrix is generated.
        matrix_B (np.ndarray): Structured circulant matrix for RZ rotations with shape (n_qubits, 80).
                               If None, a default circulant matrix is generated.
        matrix_C (np.ndarray): Structured circulant matrix for RX rotations with shape (n_qubits, 80).
                               If None, a default circulant matrix is generated.
        tau (float): Fixed threshold for the correlation-guided entanglement block (default: 0.5).
        corr_matrix (np.ndarray): Classical correlation matrix of shape (n_qubits, n_qubits).
                                  If None, a default matrix based on ring proximity is generated.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma: float = 1.0,
                 matrix_A: np.ndarray = None,
                 matrix_B: np.ndarray = None,
                 matrix_C: np.ndarray = None,
                 tau: float = 0.5,
                 corr_matrix: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.gamma = gamma
        self.tau = tau

        # Initialize structured circulant matrices for each basis rotation
        if matrix_A is None:
            self.matrix_A = self._generate_circulant_matrix(n_qubits, 80)
        else:
            self.matrix_A = matrix_A

        if matrix_B is None:
            self.matrix_B = self._generate_circulant_matrix(n_qubits, 80)
        else:
            self.matrix_B = matrix_B

        if matrix_C is None:
            self.matrix_C = self._generate_circulant_matrix(n_qubits, 80)
        else:
            self.matrix_C = matrix_C

        # Initialize correlation matrix for fixed-threshold correlation-guided entanglement block
        if corr_matrix is None:
            corr = np.zeros((n_qubits, n_qubits))
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    # Assign higher correlations for adjacent (nearest-neighbor) qubits
                    dist = min(abs(i - j), n_qubits - abs(i - j))
                    if dist == 1:
                        corr_val = 0.7
                    elif dist == 2:
                        corr_val = 0.4
                    else:
                        corr_val = 0.2
                    corr[i, j] = corr_val
                    corr[j, i] = corr_val
            self.corr_matrix = corr
        else:
            self.corr_matrix = corr_matrix

    @staticmethod
    def _generate_circulant_matrix(n_qubits: int, n_features: int) -> np.ndarray:
        """Generate a structured circulant matrix of shape (n_qubits, n_features).

        Each row is a cyclic shift of a randomly generated base vector, and rows are L2-normalized.
        """
        base_vector = np.random.randn(n_features)
        matrix = np.array([np.roll(base_vector, i) for i in range(n_qubits)])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / norms

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Simplified Fixed-Scale Triple-Basis Feature Map quantum circuit.

        The circuit applies:
          1. RY rotations on each qubit using matrix A scaled by gamma.
          2. A uniform entanglement layer U_uni1 as a nearest-neighbor CNOT ring.
          3. RZ rotations on each qubit using matrix B scaled by gamma.
          4. A fixed-threshold, correlation-guided entanglement block (U_fixed) applying CNOTs
             between qubit pairs whose correlation exceeds tau.
          5. RX rotations on each qubit using matrix C scaled by gamma.
          6. A final uniform entanglement layer U_uni2 as a nearest-neighbor CNOT ring.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        
        # 1. First Basis Encoding: Apply RY rotations
        for i in range(self.n_qubits):
            theta1 = self.gamma * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])
        
        # 2. Uniform Entanglement Layer U_uni1: Nearest-neighbor CNOT ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # 3. Second Basis Encoding: Apply RZ rotations
        for i in range(self.n_qubits):
            theta2 = self.gamma * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])
        
        # 4. Fixed-Threshold Correlation-Guided Entanglement Block U_fixed
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                if self.corr_matrix[i, j] > self.tau:
                    qml.CNOT(wires=[i, j])
        
        # 5. Third Basis Encoding: Apply RX rotations
        for i in range(self.n_qubits):
            theta3 = self.gamma * float(np.dot(self.matrix_C[i, :], x))
            qml.RX(phi=theta3, wires=[i])
        
        # 6. Final Uniform Entanglement Layer U_uni2: Nearest-neighbor CNOT ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
