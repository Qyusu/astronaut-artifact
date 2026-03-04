import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleBasisExtendedEntangledFeatureMap(BaseFeatureMap):
    """Triple-Basis Extended Entangled Feature Map.

    This feature map embeds an 80-dimensional PCA-reduced MNIST sample into a quantum state via three
    sequential, fixed, linear transformations with interleaved entanglement layers.

    The stages are as follows:
      1. First Basis Encoding (RY rotations):
         For each qubit i, compute the angle
             θ^(1)_i(x) = γ_A * ∑_{j=1}^{80} A_{ij} x_j
         and apply the RY rotation.
      2. Hybrid Entanglement Block (U_hybrid):
         Apply a sequence of CNOT gates: first, a ring of nearest-neighbor CNOTs, and then a ring of
         next-nearest-neighbor CNOTs.
      3. Second Basis Encoding (RZ rotations):
         For each qubit i, compute the angle
             θ^(2)_i(x) = γ_B * ∑_{j=1}^{80} B_{ij} x_j
         and apply the RZ rotation.
      4. Selective Long-Range Entanglement (U_long):
         Apply CNOT gates connecting preselected qubit pairs to enhance global mixing.
      5. Third Basis Encoding (RX rotations):
         For each qubit i, compute the angle
             θ^(3)_i(x) = γ_C * ∑_{j=1}^{80} C_{ij} x_j
         and apply the RX rotation.
      6. Optional Final Entanglement (U_final):
         An optional minimal entangling layer is applied via a nearest-neighbor ring of CNOT gates.

    The overall feature map is given by:
      |Φ(x)⟩ = U_final [ ⨂_{i=1}^n RX(θ^(3)_i(x)) ] U_long [ ⨂_{i=1}^n RZ(θ^(2)_i(x)) ]
               U_hybrid [ ⨂_{i=1}^n RY(θ^(1)_i(x)) ] |0⟩^(⊗n).

    Args:
        n_qubits (int): Number of qubits (default 10).
        use_final_entanglement (bool): Whether to apply an optional final entanglement layer (default False).
        gamma_A (float): Scaling factor for the first rotation angles (default 1.0).
        gamma_B (float): Scaling factor for the second rotation angles (default 1.0).
        gamma_C (float): Scaling factor for the third rotation angles (default 1.0).
        matrix_A (np.ndarray): Coefficient matrix for RY rotations of shape (n_qubits, 80). 
                               If None, a default sine-based matrix is used.
        matrix_B (np.ndarray): Coefficient matrix for RZ rotations of shape (n_qubits, 80).
                               If None, a default cosine-based matrix is used.
        matrix_C (np.ndarray): Coefficient matrix for RX rotations of shape (n_qubits, 80).
                               If None, a default sine-based matrix with a phase offset is used.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 use_final_entanglement: bool = False,
                 gamma_A: float = 1.0,
                 gamma_B: float = 1.0,
                 gamma_C: float = 1.0,
                 matrix_A: np.ndarray = None,
                 matrix_B: np.ndarray = None,
                 matrix_C: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.use_final_entanglement: bool = use_final_entanglement
        self.gamma_A: float = gamma_A
        self.gamma_B: float = gamma_B
        self.gamma_C: float = gamma_C

        # Initialize matrix_A for RY rotations using a sine-based function if not provided.
        if matrix_A is None:
            self.matrix_A: np.ndarray = np.sin(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_A: np.ndarray = matrix_A

        # Initialize matrix_B for RZ rotations using a cosine-based function if not provided.
        if matrix_B is None:
            self.matrix_B: np.ndarray = np.cos(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_B: np.ndarray = matrix_B

        # Initialize matrix_C for RX rotations using a sine-based function with phase shift if not provided.
        if matrix_C is None:
            self.matrix_C: np.ndarray = np.sin(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81 + np.pi / 4)
        else:
            self.matrix_C: np.ndarray = matrix_C

        # Prepare selective long-range entanglement pairs (U_long).
        # For even number of qubits, pair each qubit i with qubit i + n_qubits/2 (mod n_qubits).
        if self.n_qubits % 2 == 0:
            self.long_range_pairs = [[i, i + self.n_qubits // 2] for i in range(self.n_qubits // 2)]
        else:
            # For odd number of qubits, generate unique pairs based on a similar strategy.
            pairs = []
            for i in range(self.n_qubits):
                j = (i + self.n_qubits // 2) % self.n_qubits
                pair = sorted([i, j])
                if pair not in pairs:
                    pairs.append(pair)
            self.long_range_pairs = pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Triple-Basis Extended Entangled Feature Map quantum circuit.

        Args:
            x (np.ndarray): Input data vector of shape (80,), with each element normalized.
        """
        
        # 1. First Basis Encoding: Apply RY rotations using matrix_A and gamma_A.
        for i in range(self.n_qubits):
            theta1: float = self.gamma_A * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])

        # 2. Hybrid Entanglement Block (U_hybrid):
        #    a) Nearest-neighbor entanglement in a ring.
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        #    b) Next-nearest-neighbor entanglement: connect each qubit to the qubit two positions ahead (cyclic).
        for i in range(self.n_qubits):
            target = (i + 2) % self.n_qubits
            qml.CNOT(wires=[i, target])

        # 3. Second Basis Encoding: Apply RZ rotations using matrix_B and gamma_B.
        for i in range(self.n_qubits):
            theta2: float = self.gamma_B * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])

        # 4. Selective Long-Range Entanglement (U_long):
        #    Apply CNOT gates on preselected qubit pairs to boost global mixing.
        for pair in self.long_range_pairs:
            qml.CNOT(wires=pair)

        # 5. Third Basis Encoding: Apply RX rotations using matrix_C and gamma_C.
        for i in range(self.n_qubits):
            theta3: float = self.gamma_C * float(np.dot(self.matrix_C[i, :], x))
            qml.RX(phi=theta3, wires=[i])

        # 6. Optional Final Entanglement (U_final):
        #    Apply a minimal entangling layer via a nearest-neighbor ring.
        if self.use_final_entanglement:
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
