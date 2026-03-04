import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridPermutativeDualStageSymmetricEntanglementFeatureMap(BaseFeatureMap):
    """Hybrid Permutative Dual-Stage with Symmetric Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 non-overlapping blocks (8 features per qubit).
    In the first encoding stage (U_enc1), each qubit is rotated sequentially using RY and RZ rotations with scaling parameters
    alpha and beta. A forward cyclic (ring) entanglement (U_ring) is then applied via CNOT gates connecting each qubit
    to its immediate neighbor (using modulo arithmetic). Next, a fixed permutation (U_perm) is implemented using a preset
    sequence of SWAP gates (derived from classical correlation analysis) to reorder qubits and promote global mixing.
    In the second encoding stage (U_enc2), another round of RY and RZ rotations is applied with independent parameters
    (alpha_prime and beta_prime). Finally, a symmetric entanglement layer (U_sym) applies dual CNOT operations for each
    qubit, entangling it with both its succeeding and preceding neighbors, thereby capturing bidirectional correlations.

    The overall circuit is given by:
        |Φ(x)> = U_sym · U_enc2 · U_perm · U_ring · U_enc1 |0>^(⊗10)

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10 (with 8 features per qubit).
        alpha (float, optional): Scaling parameter for RY rotations in U_enc1. Default is 0.5.
        beta (float, optional): Scaling parameter for RZ rotations in U_enc1. Default is 0.3.
        alpha_prime (float, optional): Scaling parameter for RY rotations in U_enc2. Default is 0.6.
        beta_prime (float, optional): Scaling parameter for RZ rotations in U_enc2. Default is 0.4.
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
        """Creates the quantum circuit for the Hybrid Permutative Dual-Stage with Symmetric Entanglement feature map.

        The 80-dimensional input is divided into 10 blocks (8 features per qubit). The first encoding stage U_enc1 applies
        sequential RY and RZ rotations for each qubit using the scaling parameters (alpha, beta). A forward cyclic entanglement
        layer U_ring is implemented via CNOT gates from qubit q to (q+1)%n_qubits. A fixed permutation layer U_perm is
        then executed through a predetermined sequence of SWAP gates (for a 10-qubit system, the permutation P = [0, 5, 2, 7, 4, 9, 6, 1, 8, 3]
        is achieved by swapping qubits in the cycle (1, 7, 3, 9, 5)). Next, a second encoding stage U_enc2 applies additional
        RY and RZ rotations with independent parameters (alpha_prime, beta_prime). Finally, a symmetric entanglement layer U_sym
        applies dual CNOT operations on each qubit with its succeeding and preceding neighbors.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Ensure the input length can be evenly partitioned among the qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits

        # First encoding stage: U_enc1
        for q in range(self.n_qubits):
            start_index: int = q * block_size
            end_index: int = (q + 1) * block_size
            block: np.ndarray = x[start_index:end_index]
            for feature in block:
                # Apply RY rotation with angle = alpha * feature
                qml.RY(phi=self.alpha * feature, wires=[q])
                # Apply RZ rotation with angle = beta * feature
                qml.RZ(phi=self.beta * feature, wires=[q])

        # Forward cyclic entanglement: U_ring
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Fixed permutation layer: U_perm
        # For a 10-qubit system, we use the fixed permutation P = [0, 5, 2, 7, 4, 9, 6, 1, 8, 3].
        # This permutation can be realized via the SWAP sequence: SWAP(1,7) -> SWAP(1,3) -> SWAP(1,9) -> SWAP(1,5)
        if self.n_qubits == 10:
            qml.SWAP(wires=[1, 7])
            qml.SWAP(wires=[1, 3])
            qml.SWAP(wires=[1, 9])
            qml.SWAP(wires=[1, 5])
        else:
            # For qubit numbers other than 10, a different fixed permutation should be defined.
            pass

        # Second encoding stage: U_enc2
        for q in range(self.n_qubits):
            start_index: int = q * block_size
            end_index: int = (q + 1) * block_size
            block: np.ndarray = x[start_index:end_index]
            for feature in block:
                # Apply RY rotation with angle = alpha_prime * feature
                qml.RY(phi=self.alpha_prime * feature, wires=[q])
                # Apply RZ rotation with angle = beta_prime * feature
                qml.RZ(phi=self.beta_prime * feature, wires=[q])

        # Symmetric entanglement layer: U_sym
        # Each qubit is entangled with its immediate neighbor in both directions
        for q in range(self.n_qubits):
            # Entangle with succeeding neighbor
            target_forward: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target_forward])
            # Entangle with preceding neighbor
            target_backward: int = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, target_backward])

        # Note: Additional redundant encoding strategies (overlapping feature subsets) can be integrated here if desired,
        # but are omitted to maintain the fixed, linear encoding regime.