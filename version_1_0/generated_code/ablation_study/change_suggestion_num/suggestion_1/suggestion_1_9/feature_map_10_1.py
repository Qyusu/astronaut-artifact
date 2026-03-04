import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithSymmetricAndDiametricalEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Symmetric & Diametrical Entanglement Feature Map.

    This feature map applies a series of operations on an 80-dimensional input vector that is
    partitioned into n_qubits (e.g., 10) blocks. Each block contains 8 features. The circuit
    is constructed as follows:

    1. U_enc1    = For each qubit, apply a sequence of Rz and Ry rotations, with angles scaled by
                   constants beta and alpha, respectively, to encode the block features.
    2. U_ring    = Apply a cyclic ring entanglement using CNOT gates between each qubit and its next neighbor.
    3. U_enc2    = Re-embed the data on each qubit using a new set of rotations with constants beta_prime and alpha_prime.
    4. U_sym     = Apply symmetric entanglement by performing bidirectional CNOTs between each qubit and
                   both its right and left neighbors.
    5. U_cross   = Apply diametrical (cross) entanglement by coupling each qubit in the first half
                   with its opposite partner (i + n_qubits/2 mod n_qubits).

    The overall transformation is given by:
      |Φ(x)⟩ = U_cross · U_sym · U_enc2 · U_ring · U_enc1 |0⟩^(⊗ n_qubits).

    Hyperparameters:
      n_qubits    : Number of qubits to use (should evenly partition the input, e.g., 10 for 80 features).
      alpha       : Scaling constant for Ry rotations in the first encoding stage (default: 0.5).
      beta        : Scaling constant for Rz rotations in the first encoding stage (default: 0.3).
      alpha_prime : Scaling constant for Ry rotations in the second encoding stage (default: 0.6).
      beta_prime  : Scaling constant for Rz rotations in the second encoding stage (default: 0.4).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3, alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        """Initialize the Dual-Layer Encoding with Symmetric & Diametrical Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for an 80-dimensional input).
            alpha (float, optional): Scaling constant for Ry in the first encoding. Defaults to 0.5.
            beta (float, optional): Scaling constant for Rz in the first encoding. Defaults to 0.3.
            alpha_prime (float, optional): Scaling constant for Ry in the second encoding. Defaults to 0.6.
            beta_prime (float, optional): Scaling constant for Rz in the second encoding. Defaults to 0.4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the dual-layer encoding with symmetric and diametrical entanglement.

        The operations are applied in the following sequence:
          1. U_enc1  : Encode each qubit with Rz and Ry rotations based on its corresponding block of 8 features.
          2. U_ring  : Apply cyclic ring entanglement using CNOT gates between adjacent qubits.
          3. U_enc2  : Re-embed the input data with a second set of Rz and Ry rotations using different scales.
          4. U_sym   : Reinforce local correlations with bidirectional CNOT gates (symmetric entanglement).
          5. U_cross : Create global correlations by coupling qubits in the first half
                      of the circuit with their diametrically opposite partners.

        Args:
            x (np.ndarray): Input data array of shape (80,) with values normalized in [0, 1].

        Raises:
            ValueError: If the length of the input x is not divisible by the number of qubits.
        """
        # Ensure the input length is divisible by the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # For 80 features and 10 qubits, block_size = 8

        # U_enc1: First encoding stage using Rz and Ry rotations for each qubit
        for q in range(self.n_qubits):
            block_features = x[q * block_size : (q + 1) * block_size]
            for feature in block_features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement with adjacent qubits via CNOT gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage re-uploading the data with new rotation parameters
        for q in range(self.n_qubits):
            block_features = x[q * block_size : (q + 1) * block_size]
            for feature in block_features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_sym: Symmetric entanglement using bidirectional CNOTs with immediate neighbors
        for q in range(self.n_qubits):
            right_q = (q + 1) % self.n_qubits
            left_q = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, right_q])
            qml.CNOT(wires=[q, left_q])

        # U_cross: Diametrical cross entanglement connecting qubits with their opposite partners
        half = self.n_qubits // 2
        for q in range(half):
            opposite_q = (q + half) % self.n_qubits
            qml.CNOT(wires=[q, opposite_q])

        # End of feature map construction
