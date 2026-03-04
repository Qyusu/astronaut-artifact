import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class HybridDualBasisEntangledFeatureMap(BaseFeatureMap):
    """Hybrid Dual-Basis Entangled Feature Map.

    This feature map embeds an 80-dimensional PCA-reduced MNIST sample into a quantum state via a fixed, linear transformation.

    For each qubit i:
      1. Compute the first rotation angle:
           θ⁽¹⁾ᵢ(x) = γ_A * ∑₍j=1₎⁸⁰ A₍ij₎ xⱼ
         and apply an RY rotation with that angle.
      2. Apply a hybrid entanglement unitary Uₕᵧbri𝑑 consisting of sequential CNOT gates connecting
         nearest neighbors and then next-nearest neighbors in a ring structure.
      3. Compute the second rotation angle:
           θ⁽²⁾ᵢ(x) = γ_B * ∑₍j=1₎⁸⁰ B₍ij₎ xⱼ
         and apply an RZ rotation with that angle.
      4. Optionally, apply a secondary hybrid entanglement layer Uₕᵧbri𝑑,₂ (if enabled) with the same
         connectivity to further mix the features.

    The overall quantum circuit is given by:
      |Φ(x)⟩ = Uₕᵧbri𝑑,₂ [ ⨂₍i=1₎ⁿ R_Z(θ⁽²⁾ᵢ(x)) ] Uₕᵧbri𝑑 [ ⨂₍i=1₎ⁿ R_Y(θ⁽¹⁾ᵢ(x)) ] |0⟩^(⊗n).

    Args:
        n_qubits (int): Number of qubits (default is 10).
        use_second_entanglement (bool): Whether to apply a second hybrid entanglement layer after the RZ rotations (default is False).
        gamma_A (float): Normalization factor for the first rotation angles (default is 1.0).
        gamma_B (float): Normalization factor for the second rotation angles (default is 1.0).
        matrix_A (np.ndarray): Fixed coefficient matrix for computing the RY rotation angles with shape (n_qubits, 80).
                               If None, a default sine-based matrix is used.
        matrix_B (np.ndarray): Fixed coefficient matrix for computing the RZ rotation angles with shape (n_qubits, 80).
                               If None, a default cosine-based matrix is used.
    """

    def __init__(self, 
                 n_qubits: int = 10,
                 use_second_entanglement: bool = False,
                 gamma_A: float = 1.0,
                 gamma_B: float = 1.0,
                 matrix_A: np.ndarray = None,
                 matrix_B: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.use_second_entanglement: bool = use_second_entanglement
        self.gamma_A: float = gamma_A
        self.gamma_B: float = gamma_B

        # Initialize the coefficient matrix for the first rotation (RY gate).
        # Default: a sine-based matrix of shape (n_qubits, 80).
        if matrix_A is None:
            self.matrix_A: np.ndarray = np.sin(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_A: np.ndarray = matrix_A

        # Initialize the coefficient matrix for the second rotation (RZ gate).
        # Default: a cosine-based matrix of shape (n_qubits, 80).
        if matrix_B is None:
            self.matrix_B: np.ndarray = np.cos(np.outer(np.arange(1, n_qubits + 1), np.arange(1, 81)) * np.pi / 81)
        else:
            self.matrix_B: np.ndarray = matrix_B

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Hybrid Dual-Basis Entangled Feature Map.

        The circuit applies two fixed, linear transformations to the input features to compute rotation angles for RY and RZ
        gates. After the first encoding, a hybrid entanglement layer consisting of nearest-neighbor and next-nearest-neighbor
        CNOT operations is applied. Following the second encoding via RZ rotations, an optional secondary entanglement layer
        can be applied to further mix the feature information.

        Args:
            x (np.ndarray): Input data vector with shape (80,), with each element normalized, typically, to [0, 1].
        """
        
        # 1. First basis encoding: compute θ⁽¹⁾ᵢ(x) and apply RY rotations.
        for i in range(self.n_qubits):
            theta1: float = self.gamma_A * float(np.dot(self.matrix_A[i, :], x))
            qml.RY(phi=theta1, wires=[i])

        # 2. Apply hybrid entanglement unitary Uₕᵧbri𝑑.
        # First, nearest-neighbor entanglement in a ring.
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Next, next-nearest-neighbor entanglement in a ring.
        for i in range(self.n_qubits):
            target = (i + 2) % self.n_qubits
            qml.CNOT(wires=[i, target])

        # 3. Second basis encoding: compute θ⁽²⁾ᵢ(x) and apply RZ rotations.
        for i in range(self.n_qubits):
            theta2: float = self.gamma_B * float(np.dot(self.matrix_B[i, :], x))
            qml.RZ(phi=theta2, wires=[i])

        # 4. Optionally, apply a second hybrid entanglement layer Uₕᵧbri𝑑,₂.
        if self.use_second_entanglement:
            # Nearest-neighbor entanglement for the second layer.
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Next-nearest-neighbor entanglement for the second layer.
            for i in range(self.n_qubits):
                target = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, target])
