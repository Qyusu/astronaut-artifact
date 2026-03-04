import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedTripleBasisFeatureMapWithoutPhaseDamping(BaseFeatureMap):
    """Optimized Triple-Basis Feature Map without Phase Damping.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state using fixed, non-trainable operations.
    The encoding is performed in three stages using fixed linear transformations with structured circulant matrices A, B, and C, which
    enforce controlled partial orthogonality. A single normalization constant (gamma) is applied uniformly across all rotation
    layers to scale the rotation angles. 

    The circuit is constructed as follows:
      1. For each qubit i, compute θ^(1)_i(x) = gamma * Σ₍j=1₎⁸⁰ A[i, j] * x[j] and apply an RY rotation.
      2. Apply a lightweight uniform entanglement layer U_uni1, implemented as a nearest-neighbor CNOT ring.
      3. For each qubit i, compute θ^(2)_i(x) = gamma * Σ₍j=1₎⁸⁰ B[i, j] * x[j] and apply an RZ rotation.
      4. Apply a fixed-threshold correlation-guided entanglement block U_fixed: for each qubit pair (i, j) whose classical
         correlation (from a precomputed correlation matrix) exceeds a fixed threshold (tau), apply a CNOT gate.
      5. Apply an additional uniform entanglement layer U_uni2 (another nearest-neighbor CNOT ring).
      6. For each qubit i, compute θ^(3)_i(x) = gamma * Σ₍j=1₎⁸⁰ C[i, j] * x[j] and apply an RX rotation.

    The overall state is given by:
      |Φ(x)⟩ = U_uni2 [ ⨂ RX(θ^(3)_i(x) ) ] U_fixed [ ⨂ RZ(θ^(2)_i(x) ) ] U_uni1 [ ⨂ RY(θ^(1)_i(x) ) ] |0⟩^(⊗n).

    Args:
        n_qubits (int): Number of qubits (default: 10).
        gamma (float): Normalization constant for scaling rotation angles (default: 1.0).
        matrix_A (np.ndarray): Structured circulant matrix for RY rotations, shape (n_qubits, 80).
                               If None, a default circulant matrix is generated.
        matrix_B (np.ndarray): Structured circulant matrix for RZ rotations, shape (n_qubits, 80).
                               If None, a default circulant matrix is generated.
        matrix_C (np.ndarray): Structured circulant matrix for RX rotations, shape (n_qubits, 80).
                               If None, a default circulant matrix is generated.
        tau (float): Fixed threshold for the correlation-guided entanglement block (default: 0.3).
        corr_matrix (np.ndarray): Classical correlation matrix of shape (n_qubits, n_qubits).
                                  If None, a default matrix based on ring proximity is generated.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma: float = 1.0,
                 matrix_A: np.ndarray = None,
                 matrix_B: np.ndarray = None,
                 matrix_C: np.ndarray = None,
                 tau: float = 0.3,
                 corr_matrix: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.tau: float = tau

        # Initialize structured circulant matrices for each basis rotation
        if matrix_A is None:
            self.matrix_A: np.ndarray = self._generate_circulant_matrix(n_qubits, 80)
        else:
            self.matrix_A = matrix_A

        if matrix_B is None:
            self.matrix_B: np.ndarray = self._generate_circulant_matrix(n_qubits, 80)
        else:
            self.matrix_B = matrix_B

        if matrix_C is None:
            self.matrix_C: np.ndarray = self._generate_circulant_matrix(n_qubits, 80)
        else:
            self.matrix_C = matrix_C

        # Initialize a default classical correlation matrix if not provided
        if corr_matrix is None:
            corr = np.zeros((n_qubits, n_qubits))
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    d = min(abs(i - j), n_qubits - abs(i - j))
                    if d == 1:
                        corr_val = 0.6
                    elif d == 2:
                        corr_val = 0.4
                    else:
                        corr_val = 0.2
                    corr[i, j] = corr_val
                    corr[j, i] = corr_val
            self.corr_matrix: np.ndarray = corr
        else:
            self.corr_matrix = corr_matrix

    @staticmethod
    def _generate_circulant_matrix(n_qubits: int, n_features: int) -> np.ndarray:
        """Generate a structured circulant matrix of shape (n_qubits, n_features).

        Each row is a cyclic shift of a base vector and is L2-normalized to enforce controlled partial orthogonality.
        """
        base_vector = np.random.randn(n_features)
        matrix = np.array([np.roll(base_vector, i) for i in range(n_qubits)])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / norms

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Optimized Triple-Basis Feature Map without Phase Damping quantum circuit.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # 1. First Basis Encoding: Apply RY rotations using matrix A
        for i in range(self.n_qubits):
            theta1: float = self.gamma * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])

        # 2. Uniform Entanglement Layer U_uni1: Nearest-neighbor CNOT ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # 3. Second Basis Encoding: Apply RZ rotations using matrix B
        for i in range(self.n_qubits):
            theta2: float = self.gamma * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])

        # 4. Fixed-Threshold Correlation-Guided Entanglement Block U_fixed
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                if self.corr_matrix[i, j] > self.tau:
                    qml.CNOT(wires=[i, j])

        # 5. Uniform Entanglement Layer U_uni2: Nearest-neighbor CNOT ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # 6. Third Basis Encoding: Apply RX rotations using matrix C
        for i in range(self.n_qubits):
            theta3: float = self.gamma * float(np.dot(self.matrix_C[i, :], x))
            qml.RX(phi=theta3, wires=[i])
