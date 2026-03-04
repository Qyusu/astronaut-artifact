import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RelaxedCorrelationInterleavedTripleBasisFeatureMap(BaseFeatureMap):
    """Relaxed-Correlation Interleaved Triple-Basis Feature Map.
    
    This feature map embeds an 80-dimensional PCA-reduced MNIST sample into a quantum state through three
    sequential fixed, linear transformations interleaved with entanglement blocks. In detail:
      1. First Basis Encoding: For each qubit i, the angle is computed as
             θ^(1)_i(x) = γ_A * ∑_{j=1}^{80} A_{ij} * x_j
         and an RY gate is applied.
      2. Uniform Entanglement Block U_uniform1: A ring of nearest-neighbor CNOT gates is applied to uniformly
         mix the encoded quantum states.
      3. Second Basis Encoding: For each qubit i, the angle is computed as
             θ^(2)_i(x) = γ_B * ∑_{j=1}^{80} B_{ij} * x_j
         and an RZ gate is applied.
      4. Correlation-Guided Entanglement Block U_corr: Qubit pairs are selectively entangled via CNOT gates if their
         correlation (derived from a classical correlation matrix) exceeds an adaptive threshold computed using
         robust statistical measures (median and IQR).
      5. Third Basis Encoding: For each qubit i, the angle is computed as
             θ^(3)_i(x) = γ_C * ∑_{j=1}^{80} C_{ij} * x_j
         and an RX gate is applied.
      6. Final Uniform Entanglement Block U_uniform2: A lightweight final nearest-neighbor entanglement layer
         consolidates the quantum information.
    
    The overall circuit is:
      |Φ(x)⟩ = U_uniform2 [ ⨂_{i=1}^{n} RX(θ^(3)_i(x)) ]
                U_corr [ ⨂_{i=1}^{n} RZ(θ^(2)_i(x)) ]
                U_uniform1 [ ⨂_{i=1}^{n} RY(θ^(1)_i(x)) ] |0⟩^(⊗n).
    
    Args:
        n_qubits (int): Number of qubits (default: 10).
        gamma_A (float): Scaling factor for the RY rotation angles (default: 1.0).
        gamma_B (float): Scaling factor for the RZ rotation angles (default: 1.0).
        gamma_C (float): Scaling factor for the RX rotation angles (default: 1.0).
        matrix_A (np.ndarray): Coefficient matrix for RY rotations of shape (n_qubits, 80).
                               If None, a default sine-based matrix is used.
        matrix_B (np.ndarray): Coefficient matrix for RZ rotations of shape (n_qubits, 80).
                               If None, a default cosine-based matrix is used.
        matrix_C (np.ndarray): Coefficient matrix for RX rotations of shape (n_qubits, 80).
                               If None, a default sine-based matrix with a phase offset is used.
        tau (float): Adaptive threshold for the correlation-guided entanglement block. If None, it is computed
                     from the correlation matrix using median and IQR (default: None).
        corr_matrix (np.ndarray): Classical correlation matrix of shape (n_qubits, n_qubits). If None, a default
                                  matrix is generated to simulate moderate correlations.
        use_final_uniform (bool): Whether to apply the final uniform entanglement layer (default: True).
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

        # Initialize coefficient matrices for the three basis rotations
        if matrix_A is None:
            # Default: sine-based coefficients for RY rotations
            self.matrix_A = np.sin(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_A = matrix_A

        if matrix_B is None:
            # Default: cosine-based coefficients for RZ rotations
            self.matrix_B = np.cos(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_B = matrix_B

        if matrix_C is None:
            # Default: sine-based coefficients with a phase offset for RX rotations
            self.matrix_C = np.sin(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81 + np.pi / 4)
        else:
            self.matrix_C = matrix_C

        # Initialize the classical correlation matrix for the correlation-guided entanglement block
        if corr_matrix is None:
            # Create a default symmetric correlation matrix based on qubit distances in a ring
            corr = np.zeros((n_qubits, n_qubits))
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    distance = min(abs(i - j), n_qubits - abs(i - j))
                    if distance == 1:
                        corr[i, j] = 0.5
                        corr[j, i] = 0.5
                    elif distance == 2:
                        corr[i, j] = 0.3
                        corr[j, i] = 0.3
                    else:
                        corr[i, j] = 0.2
                        corr[j, i] = 0.2
            self.corr_matrix = corr
        else:
            self.corr_matrix = corr_matrix

        # Compute adaptive threshold tau if not provided
        if tau is None:
            # Extract the upper triangular off-diagonal elements
            triu_indices = np.triu_indices(n_qubits, k=1)
            corr_vals = self.corr_matrix[triu_indices]
            median_val = np.median(corr_vals)
            iqr_val = np.percentile(corr_vals, 75) - np.percentile(corr_vals, 25)
            # Adaptive threshold: relaxed by subtracting half the IQR from the median
            self.tau = median_val - 0.5 * iqr_val
        else:
            self.tau = tau

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Relaxed-Correlation Interleaved Triple-Basis Feature Map circuit.
        
        The circuit performs the following steps:
          1. Computes RY rotation angles using matrix_A and applies RY gates.
          2. Applies a uniform entanglement block (nearest-neighbor ring) U_uniform1.
          3. Computes RZ rotation angles using matrix_B and applies RZ gates.
          4. Applies a correlation-guided entanglement block U_corr based on the adaptive threshold.
          5. Computes RX rotation angles using matrix_C and applies RX gates.
          6. Optionally applies a final uniform entanglement block U_uniform2.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        
        # 1. First Basis Encoding: RY rotations with angles θ^(1)_i = γ_A * (A_i · x)
        for i in range(self.n_qubits):
            theta1 = self.gamma_A * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])
        
        # 2. Uniform Entanglement Block U_uniform1: Nearest-neighbor ring entanglement
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # 3. Second Basis Encoding: RZ rotations with angles θ^(2)_i = γ_B * (B_i · x)
        for i in range(self.n_qubits):
            theta2 = self.gamma_B * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])
        
        # 4. Correlation-Guided Entanglement Block U_corr:
        #    Entangle qubit pairs if their correlation exceeds the adaptive threshold
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                if self.corr_matrix[i, j] > self.tau:
                    qml.CNOT(wires=[i, j])
        
        # 5. Third Basis Encoding: RX rotations with angles θ^(3)_i = γ_C * (C_i · x)
        for i in range(self.n_qubits):
            theta3 = self.gamma_C * float(np.dot(self.matrix_C[i, :], x))
            qml.RX(phi=theta3, wires=[i])
        
        # 6. Final Uniform Entanglement Block U_uniform2 (optional):
        if self.use_final_uniform:
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
