import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithPermutativeMixingAndDiametricalCrossEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Permutative Mixing and Diametrical Cross Entanglement Feature Map.

    This feature map divides an 80-dimensional input (PCA-reduced) into 10 non-overlapping blocks,
    each corresponding to a qubit. The circuit performs the following operations:
      1. U_enc1: For each qubit, apply sequential RZ and RY rotations using calibrated constants (beta and alpha)
         on each feature in its block.
      2. U_ring: Apply a cyclic ring entanglement layer by connecting each qubit to its immediate neighbor
         via CNOT gates.
      3. U_enc2: Apply a second encoding stage with new constants (beta_prime and alpha_prime) using the same block
         structure as U_enc1.
      4. U_perm: Execute a fixed permutation layer using SWAP gates to reorder qubit states for global mixing.
      5. U_sym: Apply a symmetric entanglement layer by coupling each qubit bi-directionally with its adjacent
         neighbors using CNOT gates.
      6. U_cross: Apply a diametrical cross-entanglement layer by connecting each qubit with its diametrically
         opposite partner (i.e., qubit (i+5) mod 10).

    Overall, the quantum state is prepared as:
      |Φ(x)⟩ = U_cross · U_sym · U_perm · U_enc2 · U_ring · U_enc1 |0⟩^(⊗ n_qubits)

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
        Constructs the quantum circuit for the Dual-Layer Encoding with Permutative Mixing and Diametrical Cross Entanglement.

        The input x is expected to be an 80-dimensional array (PCA-reduced), which is split into 10 blocks (one per qubit).
        Each block of 8 features is used in two encoding stages sandwiching entanglement and permutation layers.

        Circuit Breakdown:
          U_enc1   : For each qubit, apply a series of RZ (with beta scaling) followed by RY (with alpha scaling) rotations.
          U_ring   : Apply a cyclic ring of CNOT gates connecting each qubit to its immediate neighbor.
          U_enc2   : Repeat the encoding with new parameters: RZ (with beta_prime scaling) then RY (with alpha_prime scaling).
          U_perm   : Reorder qubits using SWAP gates (hardware-aware fixed permutation).
          U_sym    : Apply symmetric bidirectional entanglement via CNOT gates to couple each qubit with its adjacent neighbors.
          U_cross  : Apply diametrical cross-entanglement by connecting qubits with their opposite counterparts.

        Args:
            x (np.ndarray): An array of shape (80,) containing normalized input features in [0, 1].
        """
        # Ensure the input can be evenly divided among the qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # Number of features per qubit

        # U_enc1: First encoding stage using RZ then RY rotations
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Apply cyclic ring entanglement with CNOT gates (each qubit to its neighbor)
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage using updated rotation parameters (RZ then RY rotations)
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_perm: Fixed permutation layer implemented via SWAP gates
        # Hardware-aware permutation: Swap select pairs to reorder qubit states
        qml.SWAP(wires=[1, 6])
        qml.SWAP(wires=[2, 7])
        qml.SWAP(wires=[3, 8])
        qml.SWAP(wires=[4, 9])

        # U_sym: Symmetric entanglement layer coupling each qubit with its immediate neighbors
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            prev_q: int = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
            qml.CNOT(wires=[q, prev_q])

        # U_cross: Diametrical cross-entanglement layer connecting each qubit with its opposite (q + n_qubits/2)
        for q in range(self.n_qubits // 2):
            opposite: int = (q + self.n_qubits // 2) % self.n_qubits
            qml.CNOT(wires=[q, opposite])

        # End of feature map circuit
