import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithoutPermutationAndEnhancedLocalEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Layer Encoding without Permutation and Enhanced Local Entanglement Feature Map.

    This feature map divides an 80-dimensional input into 10 non-overlapping blocks (8 features per qubit).
    The circuit applies two encoding stages interleaved with entanglement layers:
        U_enc1: Each qubit is encoded with a series of RY and RZ rotations using scaling parameters (alpha, beta).
        U_ring: A cyclic ring entanglement is created by applying CNOT gates from each qubit to its immediate neighbor
                (i.e. qubit q to qubit (q+1) mod n_qubits).
        U_enc2: A second encoding stage similar to the first, but using different parameters (alpha_prime, beta_prime).
        U_rev: A reverse cyclic entanglement layer is applied by linking each qubit to its predecessor (i.e. qubit q to qubit
               (q-1) mod n_qubits), enhancing local correlations.

    The final quantum state is given by:
        |Φ(x)> = U_rev · U_enc2 · U_ring · U_enc1 |0>^(⊗10)

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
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
        """Creates the quantum circuit for the Dual-Layer Encoding without Permutation and Enhanced Local Entanglement feature map.

        The circuit is constructed as follows:
            1. U_enc1: For each qubit, apply a series of RY and RZ rotations using parameters (alpha, beta) on its block of 8 features.
            2. U_ring: Establish a cyclic ring entanglement by applying CNOT gates from each qubit to its neighbor (q -> (q+1) mod n_qubits).
            3. U_enc2: Repeat the encoding for each qubit with a new set of rotations (using alpha_prime, beta_prime).
            4. U_rev: Apply a reverse cyclic entanglement layer by linking each qubit to its predecessor (q -> (q-1) mod n_qubits).

        Args:
            x (np.ndarray): Input data array of shape (80,), with values normalized to [0, 1].
        """
        # Ensure the input can be equally divided among the qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits

        # First encoding stage: U_enc1
        for q in range(self.n_qubits):
            start = q * block_size
            end = (q + 1) * block_size
            features = x[start:end]
            for feature in features:
                # Apply RY rotation with angle scaled by alpha
                qml.RY(phi=self.alpha * feature, wires=[q])
                # Apply RZ rotation with angle scaled by beta
                qml.RZ(phi=self.beta * feature, wires=[q])

        # Cyclic ring entanglement: U_ring
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Second encoding stage: U_enc2
        for q in range(self.n_qubits):
            start = q * block_size
            end = (q + 1) * block_size
            features = x[start:end]
            for feature in features:
                # Apply RY rotation with angle scaled by alpha_prime
                qml.RY(phi=self.alpha_prime * feature, wires=[q])
                # Apply RZ rotation with angle scaled by beta_prime
                qml.RZ(phi=self.beta_prime * feature, wires=[q])

        # Reverse cyclic entanglement: U_rev
        for q in range(self.n_qubits):
            # Connect each qubit to its predecessor (using modulo for cyclicity)
            prev_q = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, prev_q])

        # End of feature map circuit implementation
