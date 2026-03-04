import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithSymmetricDiametricalAndCZPhaseEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Symmetric, Diametrical, and CZ Phase Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 blocks (8 features per block).
    Each block is encoded on a separate qubit via a two-stage rotation encoding:
      U_enc1: For each qubit, sequentially apply RZ and RY rotations using scaling constants beta and alpha.
      U_ring: Create a cyclic ring entanglement layer by applying CNOT gates connecting each qubit to its immediate neighbor.
      U_enc2: Reapply encoding using updated rotation parameters beta_prime and alpha_prime on each block.
      U_sym: Apply a symmetric entanglement layer by connecting each qubit to both its right and left neighbor with CNOT gates.
      U_cross: Introduce diametrical cross-entanglement by coupling qubits with their opposite partner (offset by n_qubits/2).
      U_CZ: Finally, incorporate a controlled phase entanglement layer using CZ gates connecting each qubit with the (q+3) mod n_qubits neighbor.

    The overall circuit is given by:
      |Φ(x)⟩ = U_CZ · U_cross · U_sym · U_enc2 · U_ring · U_enc1 |0⟩^(⊗ n_qubits)

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        alpha (float, optional): Scaling constant for RY rotations in U_enc1. Default is 0.5.
        beta (float, optional): Scaling constant for RZ rotations in U_enc1. Default is 0.3.
        alpha_prime (float, optional): Scaling constant for RY rotations in U_enc2. Default is 0.6.
        beta_prime (float, optional): Scaling constant for RZ rotations in U_enc2. Default is 0.4.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3,
                 alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the dual-layer encoding with symmetric, diametrical, and CZ phase entanglement.

        The input x is expected to be an 80-dimensional array (PCA-reduced) that is divided into n_qubits blocks.
        Each block (of size len(x)//n_qubits) is used to perform two encoding stages interleaved with entanglement layers.

        Circuit Layers:
          U_enc1   : For each qubit, apply RZ (with beta scaling) and then RY (with alpha scaling) rotations on its block features.
          U_ring   : Connect each qubit to its immediate neighbor via CNOT gates to form a cyclic entanglement ring.
          U_enc2   : Reapply RZ (with beta_prime scaling) and RY (with alpha_prime scaling) rotations on the same blocks.
          U_sym    : Entangle each qubit bidirectionally with its adjacent neighbors using CNOT gates.
          U_cross  : Couple each qubit with its diametrically opposite partner using CNOT gates.
          U_CZ     : Connect each qubit with the (q+3) mod n_qubits neighbor using CZ gates to introduce fixed phase shifts.

        Args:
            x (np.ndarray): Input features of shape (80,), with values normalized between 0.0 and 1.0.
        """
        # Ensure the input length is divisible by the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # Number of features per qubit

        # U_enc1: First encoding stage for each qubit
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement using CNOT gates between adjacent qubits
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage with updated rotation parameters
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_sym: Symmetric entanglement layer connecting each qubit to its immediate neighbors
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            prev_q = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
            qml.CNOT(wires=[q, prev_q])

        # U_cross: Diametrical cross-entanglement layer connecting qubits with their opposites
        for q in range(self.n_qubits // 2):
            opposite = (q + self.n_qubits // 2) % self.n_qubits
            qml.CNOT(wires=[q, opposite])

        # U_CZ: Controlled-phase entanglement layer using CZ gates connecting each qubit with its (q+3) mod n_qubits neighbor
        for q in range(self.n_qubits):
            partner = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, partner])

        # End of feature map circuit
