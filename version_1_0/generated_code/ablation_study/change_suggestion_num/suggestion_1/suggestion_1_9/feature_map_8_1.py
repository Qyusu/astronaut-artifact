import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithSymmetricAndDiametricalEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Symmetric and Diametrical Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into 10 non-overlapping blocks of 8 features each.
    The construction of the circuit is as follows:

      1. U_enc1: First encoding stage. For each of the 10 qubits, 8 features are encoded by sequential
         RZ and RY rotations. The rotations are executed as:
             - RZ rotation with angle (beta * feature)
             - RY rotation with angle (alpha * feature)

      2. U_ring: A cyclic ring entanglement layer using CNOT gates connects each qubit to its immediate neighbor.
         For each qubit q, a CNOT gate is applied from qubit q to qubit (q+1) mod n_qubits.

      3. U_enc2: Second encoding stage that re-encodes each qubit using a new set of rotation parameters:
             - RZ rotation with angle (beta_prime * feature)
             - RY rotation with angle (alpha_prime * feature)

      4. U_sym: A symmetric entanglement layer that couples each qubit with both of its neighbors.
         For each qubit q, two CNOT gates are applied:
             - CNOT from qubit q to qubit (q+1) mod n_qubits
             - CNOT from qubit q to qubit (q-1) mod n_qubits

      5. U_cross: A diametrical cross-entanglement layer is implemented by connecting qubits with their
         diametrically opposite counterparts. For a 10-qubit system, for qubits 0 to 4, a CNOT gate
         is applied from qubit q to qubit (q+5) mod n_qubits.

    The total unitary operation is given by:
      |Φ(x)⟩ = U_cross · U_sym · U_enc2 · U_ring · U_enc1 |0⟩^(⊗10)

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        alpha (float, optional): Scaling constant for RY rotations in the first encoding stage. Default is 0.5.
        beta (float, optional): Scaling constant for RZ rotations in the first encoding stage. Default is 0.3.
        alpha_prime (float, optional): Scaling constant for RY rotations in the second encoding stage. Default is 0.6.
        beta_prime (float, optional): Scaling constant for RZ rotations in the second encoding stage. Default is 0.4.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3, alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map based on the following stages:
          1. U_enc1: Initial encoding with RZ and RY rotations on each qubit using parameters beta and alpha.
          2. U_ring: Cyclic ring entanglement using CNOT gates connecting each qubit to its right neighbor.
          3. U_enc2: Second encoding stage with RZ and RY rotations using parameters beta_prime and alpha_prime.
          4. U_sym: Symmetric entanglement by applying CNOT gates to both neighbors (left and right).
          5. U_cross: Diametrical cross-entanglement connecting each qubit with its opposite counterpart.

        The input x must be an 80-dimensional vector, partitioned into 10 blocks of 8 features each.

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized between 0.0 and 1.0.
        """
        # Check that input size is consistent with the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # Should be 8 for an 80-dimensional input

        # U_enc1: First encoding stage with fixed RZ and RY rotations
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement using CNOT gates between adjacent qubits
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage with a distinct set of fixed rotations
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_sym: Symmetric entanglement layer applying CNOT gates to both neighbors
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            prev_q = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
            qml.CNOT(wires=[q, prev_q])

        # U_cross: Diametrical cross-entanglement connecting each qubit with its opposite counterpart
        half = self.n_qubits // 2
        for q in range(half):
            opposite = (q + half) % self.n_qubits
            qml.CNOT(wires=[q, opposite])

        # End of feature map circuit