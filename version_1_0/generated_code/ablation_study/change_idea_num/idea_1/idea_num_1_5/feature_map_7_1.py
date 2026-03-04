import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ClusteredStructuredCirculantTripleBasisFeatureMap(BaseFeatureMap):
    """Clustered Structured-Circulant Triple-Basis Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state via three fixed linear
    transformations interleaved with specialized entanglement layers. For each qubit i, the rotation angles for
    the RY, RZ, and RX gates are computed as follows:
      θ^(1)_i(x) = γ_A * S_A(x) * ∑₍j=1₎⁸⁰ A₍ij₎ xⱼ   (RY rotation)
      θ^(2)_i(x) = γ_B * S_B(x) * ∑₍j=1₎⁸⁰ B₍ij₎ xⱼ   (RZ rotation)
      θ^(3)_i(x) = γ_C * S_C(x) * ∑₍j=1₎⁸⁰ C₍ij₎ xⱼ   (RX rotation)
    where A, B, and C are structured circulant matrices generated via controlled random processes to enforce
    partial orthogonality. The adaptive scaling factors S_k(x) (for k = A, B, C) are computed as robust
    linear combinations of the variance, median absolute deviation (MAD), and dynamic range of the input:
        S(x) = α · Var(x) + β · MAD(x) + δ · DR(x).

    The circuit is layered as follows:
      1. Apply RY rotations using matrix A.
      2. Uniform Entanglement Layer U_uni1: a nearest-neighbor CNOT ring.
      3. Apply RZ rotations using matrix B.
      4. Correlation-Guided Entanglement Block U_corr: CNOT gates are applied between qubit pairs if their
         classical correlation (from a precomputed correlation matrix) exceeds an adaptive threshold τ,
         determined via hybrid clustering-inspired measures.
      5. Uniform Entanglement Layer U_uni2: another nearest-neighbor CNOT ring.
      6. Apply RX rotations using matrix C.
      7. Final Uniform Entanglement Layer U_uni3: a concluding nearest-neighbor CNOT ring consolidates the state.

    Args:
        n_qubits (int): Number of qubits (default: 10).
        gamma_A (float): Scaling factor for RY rotation angles (default: 1.0).
        gamma_B (float): Scaling factor for RZ rotation angles (default: 1.0).
        gamma_C (float): Scaling factor for RX rotation angles (default: 1.0).
        alpha (float): Coefficient for variance in the adaptive scaling factor (default: 1.0).
        beta (float): Coefficient for MAD in the adaptive scaling factor (default: 1.0).
        delta (float): Coefficient for dynamic range in the adaptive scaling factor (default: 1.0).
        matrix_A (np.ndarray): Coefficient matrix for RY rotations of shape (n_qubits, 80).
                               If None, a default structured circulant matrix is generated.
        matrix_B (np.ndarray): Coefficient matrix for RZ rotations of shape (n_qubits, 80).
                               If None, a default structured circulant matrix is generated.
        matrix_C (np.ndarray): Coefficient matrix for RX rotations of shape (n_qubits, 80).
                               If None, a default structured circulant matrix is generated.
        tau (float): Adaptive correlation threshold for the entanglement block. If None, it is computed from
                     the correlation matrix (default: None).
        corr_matrix (np.ndarray): Classical correlation matrix of shape (n_qubits, n_qubits).
                                  If None, a default matrix is generated based on qubit distances.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma_A: float = 1.0,
                 gamma_B: float = 1.0,
                 gamma_C: float = 1.0,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 delta: float = 1.0,
                 matrix_A: np.ndarray = None,
                 matrix_B: np.ndarray = None,
                 matrix_C: np.ndarray = None,
                 tau: float = None,
                 corr_matrix: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.gamma_A = gamma_A
        self.gamma_B = gamma_B
        self.gamma_C = gamma_C
        self.alpha = alpha
        self.beta = beta
        self.delta = delta

        # Generate structured circulant matrices for A, B, and C if not provided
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

        # Generate a default classical correlation matrix if not provided
        if corr_matrix is None:
            corr = np.zeros((n_qubits, n_qubits))
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    # Assume qubits in close proximity (e.g., within a cluster) have higher correlation
                    dist = min(abs(i - j), n_qubits - abs(i - j))
                    if dist == 1:
                        corr_val = 0.8
                    elif dist == 2:
                        corr_val = 0.6
                    else:
                        corr_val = 0.3
                    corr[i, j] = corr_val
                    corr[j, i] = corr_val
            self.corr_matrix = corr
        else:
            self.corr_matrix = corr_matrix

        # Compute the adaptive threshold tau if not provided using robust statistics
        if tau is None:
            triu_indices = np.triu_indices(n_qubits, k=1)
            corr_vals = self.corr_matrix[triu_indices]
            median_val = np.median(corr_vals)
            iqr_val = np.percentile(corr_vals, 75) - np.percentile(corr_vals, 25)
            self.tau = median_val - 0.5 * iqr_val
        else:
            self.tau = tau

    @staticmethod
    def _generate_circulant_matrix(n_qubits: int, n_features: int) -> np.ndarray:
        """Generate a structured circulant matrix of shape (n_qubits, n_features).

        Each row is a cyclic shift of a base random vector, and rows are L2-normalized to enforce
        controlled orthogonality.
        """
        base_vector = np.random.randn(n_features)
        matrix = np.array([np.roll(base_vector, i) for i in range(n_qubits)])
        # Normalize each row to unit norm
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / norms

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Clustered Structured-Circulant Triple-Basis Feature Map quantum circuit.

        The circuit is built as follows:
          1. Compute adaptive scaling S(x) from robust statistics of the input x.
          2. Apply RY rotations with angles θ^(1)_i(x) = γ_A * S(x) * (A_i · x).
          3. Apply a uniform entanglement layer U_uni1 (nearest-neighbor CNOT ring).
          4. Apply RZ rotations with angles θ^(2)_i(x) = γ_B * S(x) * (B_i · x).
          5. Apply a correlation-guided entanglement block U_corr using an adaptive threshold τ.
          6. Apply another uniform entanglement layer U_uni2 (nearest-neighbor CNOT ring).
          7. Apply RX rotations with angles θ^(3)_i(x) = γ_C * S(x) * (C_i · x).
          8. Conclude with a final uniform entanglement layer U_uni3 (nearest-neighbor CNOT ring).

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Calculate robust statistical measures
        var_x = np.var(x)
        mad_x = np.median(np.abs(x - np.median(x)))
        dr_x = np.max(x) - np.min(x)
        scaling = self.alpha * var_x + self.beta * mad_x + self.delta * dr_x
        
        # 1. First Basis Encoding: RY rotations using matrix A
        for i in range(self.n_qubits):
            theta1 = self.gamma_A * scaling * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])
        
        # 2. Uniform Entanglement Layer U_uni1: Nearest-neighbor CNOT ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # 3. Second Basis Encoding: RZ rotations using matrix B
        for i in range(self.n_qubits):
            theta2 = self.gamma_B * scaling * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])
        
        # 4. Correlation-Guided Entanglement Block U_corr:
        #    Apply CNOT gates between qubit pairs with correlation above the adaptive threshold τ
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                if self.corr_matrix[i, j] > self.tau:
                    qml.CNOT(wires=[i, j])
        
        # 5. Uniform Entanglement Layer U_uni2: Another nearest-neighbor CNOT ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # 6. Third Basis Encoding: RX rotations using matrix C
        for i in range(self.n_qubits):
            theta3 = self.gamma_C * scaling * float(np.dot(self.matrix_C[i, :], x))
            qml.RX(phi=theta3, wires=[i])
        
        # 7. Final Uniform Entanglement Layer U_uni3: Final nearest-neighbor CNOT ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
