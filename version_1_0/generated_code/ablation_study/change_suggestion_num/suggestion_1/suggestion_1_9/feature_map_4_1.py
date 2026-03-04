import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingPermutativeMixingFeatureMap(BaseFeatureMap):
    """Dual-Layer Encoding with Permutative Mixing Feature Map.

    This feature map partitions an 80-dimensional input into 10 non-overlapping blocks (8 features per qubit) and uses a
    dual-stage encoding procedure interleaved with entanglement and a fixed permutation layer. In the first encoding stage,
    each qubit is rotated sequentially using RY and RZ rotations parameterized by fixed constants (alpha, beta).
    A forward cyclic entanglement layer (U_ring) is then applied via CNOT gates connecting each qubit to its neighbor (q to (q+1)%10).
    Next, a fixed permutation layer (U_perm) is implemented using SWAP gates to reorder the qubits according to the
    permutation P = [0, 5, 2, 7, 4, 9, 6, 1, 8, 3]. This permutation is realized by decomposing the non-trivial cycle
    (1, 5, 9, 3, 7) into a sequence of SWAPs. After the permutation, a second encoding stage applies another round
    of RY and RZ rotations using new parameters (alpha_prime, beta_prime) on the same block structure. Finally, a
    reverse cyclic entanglement layer (U_rev) is applied via CNOT gates connecting each qubit to its preceding neighbor.

    The overall circuit is given by:
        |Φ(x)⟩ = U_rev · U_enc2 · U_perm · U_ring · U_enc1 |0⟩^(⊗10),
    where the encoding operations U_enc1 and U_enc2 act on each block of features and the entanglement layers are
    implemented by appropriate CNOT gates.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10 (with 8 features per qubit).
        alpha (float, optional): Calibration parameter for RY rotations in the first encoding stage. Default is 0.5.
        beta (float, optional): Calibration parameter for RZ rotations in the first encoding stage. Default is 0.3.
        alpha_prime (float, optional): Calibration parameter for RY rotations in the second encoding stage. Default is 0.6.
        beta_prime (float, optional): Calibration parameter for RZ rotations in the second encoding stage. Default is 0.4.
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
        """Creates the quantum circuit for Dual-Layer Encoding with Permutative Mixing.
        
        The 80-dimensional input is divided into 10 blocks (each of size 8). The first layer (U_enc1) applies sequential
        RY and RZ rotations on each qubit using the parameters (alpha, beta). A forward cyclic entanglement (U_ring) is
        then implemented by applying CNOT gates between qubit q and (q+1)%n_qubits. A fixed permutation (U_perm) is
        subsequently applied via SWAP gates, reordering the qubits according to P = [0, 5, 2, 7, 4, 9, 6, 1, 8, 3]. After
        the permutation, a second encoding stage (U_enc2) is performed using rotations with parameters (alpha_prime, beta_prime),
        followed by a reverse cyclic entanglement (U_rev) where CNOT gates connect each qubit to (q-1)%n_qubits.
        
        Args:
            x (np.ndarray): Input array with shape (80,).
        """
        # Validate that the input can be evenly split among the qubits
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
        # The desired permutation is P = [0, 5, 2, 7, 4, 9, 6, 1, 8, 3].
        # This decomposes into the non-trivial cycle (1, 5, 9, 3, 7), which is implemented by the SWAP sequence:
        # SWAP(1,7) -> SWAP(1,3) -> SWAP(1,9) -> SWAP(1,5)
        if self.n_qubits == 10:
            qml.SWAP(wires=[1, 7])
            qml.SWAP(wires=[1, 3])
            qml.SWAP(wires=[1, 9])
            qml.SWAP(wires=[1, 5])
        else:
            # For qubit configurations other than 10, a different fixed permutation should be defined.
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
        
        # Reverse cyclic entanglement: U_rev
        for q in range(self.n_qubits):
            target: int = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
