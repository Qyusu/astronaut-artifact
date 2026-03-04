import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class CorrelationOptimizedTripleBasisInterleavedEntangledFeatureMap(BaseFeatureMap):
    """Correlation-Optimized, Triple-Basis Interleaved Entangled Feature Map.
    
    This feature map embeds an 80-dimensional PCA-reduced input into a quantum state via three sequential fixed linear
    transformations interleaved with multiple entanglement blocks. The encoding stages are as follows:
      1. First Basis Encoding: For each qubit i, compute θ^(1)_i(x) = γ_A ∑_{j=1}^{80} A_{ij} x_j and apply an RY rotation.
      2. Hybrid Entanglement Block (U_hybrid): Apply a ring of nearest-neighbor CNOT gates followed by next-nearest-neighbor
         CNOTs to uniformly mix local quantum states.
      3. Second Basis Encoding: For each qubit i, compute θ^(2)_i(x) = γ_B ∑_{j=1}^{80} B_{ij} x_j and apply an RZ rotation.
      4. Correlation-Guided Entanglement Block (U_corr): Utilize a classical correlation matrix with threshold τ to selectively
         entangle qubits exhibiting strong correlations.
      5. Third Basis Encoding: For each qubit i, compute θ^(3)_i(x) = γ_C ∑_{j=1}^{80} C_{ij} x_j and apply an RX rotation.
      6. Optional Final Entanglement (U_final): A minimal entanglement layer consolidates the encoded information.
    
    The overall circuit is constructed as:
      |Φ(x)⟩ = U_final [ ⨂_{i=1}^n RX(θ^(3)_i(x)) ] U_corr [ ⨂_{i=1}^n RZ(θ^(2)_i(x)) ]
                U_hybrid [ ⨂_{i=1}^n RY(θ^(1)_i(x)) ] |0⟩^(⊗n).
    
    Args:
        n_qubits (int): Number of qubits (default is 10).
        gamma_A (float): Scaling factor for the first rotation angles (RY) (default is 1.0).
        gamma_B (float): Scaling factor for the second rotation angles (RZ) (default is 1.0).
        gamma_C (float): Scaling factor for the third rotation angles (RX) (default is 1.0).
        matrix_A (np.ndarray): Coefficient matrix for RY rotations of shape (n_qubits, 80). If None, a sine-based matrix is used.
        matrix_B (np.ndarray): Coefficient matrix for RZ rotations of shape (n_qubits, 80). If None, a cosine-based matrix is used.
        matrix_C (np.ndarray): Coefficient matrix for RX rotations of shape (n_qubits, 80). If None, a sine-based matrix with offset is used.
        tau (float): Threshold for the correlation-guided entanglement block (default is 0.5).
        corr_matrix (np.ndarray): Classical correlation matrix of shape (n_qubits, n_qubits). If None, a default matrix is generated
                                  with high correlation (0.8) for qubit pairs at a ring distance of 3.
        use_final_entanglement (bool): Whether to apply an optional final minimal entanglement layer (default is False).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 gamma_A: float = 1.0,
                 gamma_B: float = 1.0,
                 gamma_C: float = 1.0,
                 matrix_A: np.ndarray = None,
                 matrix_B: np.ndarray = None,
                 matrix_C: np.ndarray = None,
                 tau: float = 0.5,
                 corr_matrix: np.ndarray = None,
                 use_final_entanglement: bool = False) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma_A: float = gamma_A
        self.gamma_B: float = gamma_B
        self.gamma_C: float = gamma_C
        self.tau: float = tau
        self.use_final_entanglement: bool = use_final_entanglement

        # Initialize the coefficient matrix for the first rotation (RY).
        if matrix_A is None:
            self.matrix_A: np.ndarray = np.sin(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_A: np.ndarray = matrix_A

        # Initialize the coefficient matrix for the second rotation (RZ).
        if matrix_B is None:
            self.matrix_B: np.ndarray = np.cos(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_B: np.ndarray = matrix_B

        # Initialize the coefficient matrix for the third rotation (RX) with a phase offset.
        if matrix_C is None:
            self.matrix_C: np.ndarray = np.sin(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81 + np.pi / 6)
        else:
            self.matrix_C: np.ndarray = matrix_C

        # Initialize the correlation matrix for the correlation-guided entanglement block.
        if corr_matrix is None:
            # Create a default symmetric correlation matrix where qubits with a ring distance of 3 have high correlation (0.8).
            corr = np.zeros((n_qubits, n_qubits))
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    dist = min(abs(i - j), n_qubits - abs(i - j))
                    if dist == 3:
                        corr[i, j] = 0.8
                        corr[j, i] = 0.8
            self.corr_matrix: np.ndarray = corr
        else:
            self.corr_matrix: np.ndarray = corr_matrix

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Correlation-Optimized, Triple-Basis Interleaved Entangled Feature Map circuit.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized (e.g., in [0, 1]).
        """
        
        # 1. First Basis Encoding: Compute θ^(1)_i(x) and apply RY rotations.
        for i in range(self.n_qubits):
            theta1: float = self.gamma_A * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])
        
        # 2. Hybrid Entanglement Block (U_hybrid):
        #    a) Nearest-neighbor entanglement (ring structure).
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        #    b) Next-nearest-neighbor entanglement (cyclic connections).
        for i in range(self.n_qubits):
            target = (i + 2) % self.n_qubits
            qml.CNOT(wires=[i, target])
        
        # 3. Second Basis Encoding: Compute θ^(2)_i(x) and apply RZ rotations.
        for i in range(self.n_qubits):
            theta2: float = self.gamma_B * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])
        
        # 4. Correlation-Guided Entanglement Block (U_corr):
        #    Entangle qubit pairs selectively based on the correlation matrix and threshold τ.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                if self.corr_matrix[i, j] > self.tau:
                    qml.CNOT(wires=[i, j])
        
        # 5. Third Basis Encoding: Compute θ^(3)_i(x) and apply RX rotations.
        for i in range(self.n_qubits):
            theta3: float = self.gamma_C * float(np.dot(self.matrix_C[i, :], x))
            qml.RX(phi=theta3, wires=[i])
        
        # 6. Optional Final Entanglement Layer (U_final):
        if self.use_final_entanglement:
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
