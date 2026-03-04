import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PartialOrthogonalInterleavedTripleBasisFeatureMap(BaseFeatureMap):
    """Partial-Orthogonal Interleaved Triple-Basis Feature Map.

    This feature map maps an 80-dimensional PCA-reduced data vector into a quantum state through three fixed linear
    transformations interleaved with entanglement layers. The encoding is performed in three stages using rotations
    about the Y, Z, and X axes, whose angles are computed via fixed coefficient matrices A, B, and C respectively.
    These matrices are generated using structured random techniques to enforce partial orthogonality, thereby ensuring
    a controlled overlap among features. The overall circuit is given by:

      |Φ(x)⟩ = U_final [ ⨂ RX(θ^(3)(x)) ]
                U_uni2  [ applies a uniform entanglement layer ]
                U_corr  [ applies a correlation-guided entanglement block ]
                [ ⨂ RZ(θ^(2)(x)) ]
                U_uni1  [ applies a uniform entanglement layer ]
                [ ⨂ RY(θ^(1)(x)) ] |0⟩^(⊗n)

    where:
      - θ^(1)_i(x) = γ_A * ∑_{j=1}^{80} A_{ij} x_j  (RY rotation)
      - θ^(2)_i(x) = γ_B * ∑_{j=1}^{80} B_{ij} x_j  (RZ rotation)
      - θ^(3)_i(x) = γ_C * ∑_{j=1}^{80} C_{ij} x_j  (RX rotation)
      - U_uni1 and U_uni2 are lightweight uniform entanglement layers implemented as nearest-neighbor CNOT rings.
      - U_corr is a correlation-guided entanglement block that applies CNOT gates between qubit pairs whose
        classical correlation (from a precomputed correlation matrix) exceeds an adaptive threshold τ.
      - U_final is an optional final uniform entanglement layer for additional mixing.

    Args:
        n_qubits (int): Number of qubits (default: 10).
        gamma_A (float): Scaling factor for RY rotation angles (default: 1.0).
        gamma_B (float): Scaling factor for RZ rotation angles (default: 1.0).
        gamma_C (float): Scaling factor for RX rotation angles (default: 1.0).
        matrix_A (np.ndarray): Coefficient matrix for RY rotations of shape (n_qubits, 80).
                               If None, a default partial-orthogonal matrix is generated.
        matrix_B (np.ndarray): Coefficient matrix for RZ rotations of shape (n_qubits, 80).
                               If None, a default partial-orthogonal matrix is generated.
        matrix_C (np.ndarray): Coefficient matrix for RX rotations of shape (n_qubits, 80).
                               If None, a default partial-orthogonal matrix is generated.
        tau (float): Adaptive threshold for the correlation-guided entanglement block.
                     If None, it is computed from the correlation matrix.
        corr_matrix (np.ndarray): Classical correlation matrix of shape (n_qubits, n_qubits).
                                  If None, a default matrix is generated based on qubit distances in a ring.
        use_final_uniform (bool): Whether to apply an optional final uniform entanglement layer (default: True).
    """

    def __init__(self, 
                 n_qubits: int = 10,
                 gamma_A: float = 1.0,
                 gamma_B: float = 1.0,
                 gamma_C: float = 1.0,
                 matrix_A: np.ndarray = None,
                 matrix_B: np.ndarray = None,
                 matrix_C: np.ndarray = None,
                 tau: float = None,
                 corr_matrix: np.ndarray = None,
                 use_final_uniform: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.gamma_A = gamma_A
        self.gamma_B = gamma_B
        self.gamma_C = gamma_C
        self.use_final_uniform = use_final_uniform

        # Generate default partial-orthogonal matrices if not provided
        if matrix_A is None:
            self.matrix_A = self._generate_default_matrix(n_qubits, 80)
        else:
            self.matrix_A = matrix_A

        if matrix_B is None:
            self.matrix_B = self._generate_default_matrix(n_qubits, 80)
        else:
            self.matrix_B = matrix_B

        if matrix_C is None:
            self.matrix_C = self._generate_default_matrix(n_qubits, 80)
        else:
            self.matrix_C = matrix_C

        # Generate a default classical correlation matrix if not provided
        if corr_matrix is None:
            corr = np.zeros((n_qubits, n_qubits))
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    # Define correlation based on ring distance
                    dist = min(abs(i - j), n_qubits - abs(i - j))
                    if dist == 1:
                        corr[i, j] = 0.6
                        corr[j, i] = 0.6
                    elif dist == 2:
                        corr[i, j] = 0.4
                        corr[j, i] = 0.4
                    else:
                        corr[i, j] = 0.2
                        corr[j, i] = 0.2
            self.corr_matrix = corr
        else:
            self.corr_matrix = corr_matrix

        # Compute adaptive threshold tau if not provided
        if tau is None:
            triu_indices = np.triu_indices(n_qubits, k=1)
            corr_vals = self.corr_matrix[triu_indices]
            median_val = np.median(corr_vals)
            iqr_val = np.percentile(corr_vals, 75) - np.percentile(corr_vals, 25)
            self.tau = median_val - 0.5 * iqr_val
        else:
            self.tau = tau

    @staticmethod
    def _generate_default_matrix(n_qubits: int, n_features: int) -> np.ndarray:
        """Generate a default partial-orthogonal matrix using QR decomposition.

        Args:
            n_qubits (int): Number of rows (qubits).
            n_features (int): Number of features (e.g., 80).

        Returns:
            np.ndarray: A matrix of shape (n_qubits, n_features) with partially orthogonal rows.
        """
        # Generate a random matrix of shape (n_features, n_qubits) and perform QR decomposition
        random_matrix = np.random.randn(n_features, n_qubits)
        Q, _ = np.linalg.qr(random_matrix)
        return Q.T  # Shape: (n_qubits, n_features)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Partial-Orthogonal Interleaved Triple-Basis Feature Map quantum circuit.

        The circuit performs the following steps:
          1. First Basis Encoding: Compute RY rotation angles using matrix_A and apply RY gates.
          2. Uniform Entanglement Block U_uni1: Apply a nearest-neighbor CNOT ring.
          3. Second Basis Encoding: Compute RZ rotation angles using matrix_B and apply RZ gates.
          4. Correlation-Guided Entanglement Block U_corr: Apply CNOT gates between qubit pairs whose correlation exceeds τ.
          5. Uniform Entanglement Block U_uni2: Apply an additional nearest-neighbor CNOT ring.
          6. Third Basis Encoding: Compute RX rotation angles using matrix_C and apply RX gates.
          7. Optional Final Uniform Entanglement Layer U_final: Apply a final nearest-neighbor CNOT ring if enabled.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        
        # 1. First Basis Encoding (RY rotations)
        for i in range(self.n_qubits):
            theta1 = self.gamma_A * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])
        
        # 2. Uniform Entanglement Block U_uni1: Nearest-neighbor ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # 3. Second Basis Encoding (RZ rotations)
        for i in range(self.n_qubits):
            theta2 = self.gamma_B * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])
        
        # 4. Correlation-Guided Entanglement Block U_corr
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                if self.corr_matrix[i, j] > self.tau:
                    qml.CNOT(wires=[i, j])
        
        # 5. Uniform Entanglement Block U_uni2: Another nearest-neighbor ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # 6. Third Basis Encoding (RX rotations)
        for i in range(self.n_qubits):
            theta3 = self.gamma_C * float(np.dot(self.matrix_C[i, :], x))
            qml.RX(phi=theta3, wires=[i])
        
        # 7. Optional Final Uniform Entanglement Layer U_final
        if self.use_final_uniform:
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
