import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithPostEncodingPermutationSymmetricEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Layer Encoding with Post-Encoding Permutation and Symmetric Entanglement Feature Map.

    This feature map splits an 80-dimensional input (assumed to be preprocessed via PCA) into 10 blocks (8 features per qubit).
    In the first encoding stage (U_enc1), each qubit is rotated via a sequence of RY and RZ gates with fixed scaling constants
    (alpha and beta). A cyclic ring entanglement (U_ring) is applied using CNOT gates to couple each qubit to its immediate successor.
    A second encoding stage (U_enc2) applies a further set of rotations with independent parameters (alpha_prime and beta_prime) to
    reinforce the feature embedding. After both encoding stages, a fixed permutation layer (U_perm) is implemented using SWAP gates
    in a predetermined order (for a 10-qubit device) to reorder the qubits, thereby enhancing global mixing. Finally, a symmetric
    entanglement layer (U_sym) applies bidirectional CNOT gates coupling each qubit with both its preceding and succeeding neighbors.

    Overall, the circuit implements the unitary transformation:
        |Φ(x)> = U_sym · U_perm · U_enc2 · U_ring · U_enc1 |0>^(⊗10)

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10 (with 8 features per qubit).
        alpha (float, optional): Scaling parameter for RY rotations in the first encoding stage. Default is 0.5.
        beta (float, optional): Scaling parameter for RZ rotations in the first encoding stage. Default is 0.3.
        alpha_prime (float, optional): Scaling parameter for RY rotations in the second encoding stage. Default is 0.6.
        beta_prime (float, optional): Scaling parameter for RZ rotations in the second encoding stage. Default is 0.4.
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
        """Creates the quantum circuit for the Dual-Layer Encoding with Post-Encoding Permutation and Symmetric Entanglement feature map.

        The procedure is as follows:
            1. U_enc1: For each qubit, apply a series of RY and RZ rotations using the first set of scaling parameters (alpha, beta)
               on 8 features per qubit.
            2. U_ring: Apply a cyclic ring entanglement using CNOT gates from qubit i to qubit (i+1) mod n_qubits.
            3. U_enc2: For each qubit, apply another series of RY and RZ rotations using new scaling parameters (alpha_prime, beta_prime).
            4. U_perm: Apply a fixed permutation layer using SWAP gates (for a 10-qubit system) to reorder the qubits.
            5. U_sym: Apply symmetric entanglement by coupling each qubit with its immediate neighbors via CNOT gates in both directions.

        Args:
            x (np.ndarray): Input data array of shape (80,), with values in [0, 1].
        """
        # Confirm the input length can be equally divided among qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits
        
        # First encoding stage: U_enc1
        for q in range(self.n_qubits):
            start = q * block_size
            end = (q + 1) * block_size
            features = x[start:end]
            for feature in features:
                # Apply RY rotation with angle = alpha * feature
                qml.RY(phi=self.alpha * feature, wires=[q])
                # Apply RZ rotation with angle = beta * feature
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
                # Apply RY rotation with angle = alpha_prime * feature
                qml.RY(phi=self.alpha_prime * feature, wires=[q])
                # Apply RZ rotation with angle = beta_prime * feature
                qml.RZ(phi=self.beta_prime * feature, wires=[q])

        # Post-encoding permutation layer: U_perm
        # For a 10-qubit device, use a fixed permutation defined by a predetermined series of SWAP gates.
        # Example permutation: [0, 5, 2, 7, 4, 9, 6, 1, 8, 3] can be achieved via the SWAP sequence below.
        if self.n_qubits == 10:
            qml.SWAP(wires=[1, 7])
            qml.SWAP(wires=[1, 3])
            qml.SWAP(wires=[1, 9])
            qml.SWAP(wires=[1, 5])
        else:
            # Placeholder for other qubit counts
            pass

        # Symmetric entanglement layer: U_sym
        # Each qubit is entangled with its immediate neighbors in both directions
        for q in range(self.n_qubits):
            # Entangle with the next qubit (cyclic)
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
            # Entangle with the previous qubit (cyclic)
            prev_q = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, prev_q])

        # Note: This implementation follows a linear, fixed encoding regime. Additional redundant encodings or overlapping
        # feature strategies can be integrated for further expressivity if required.