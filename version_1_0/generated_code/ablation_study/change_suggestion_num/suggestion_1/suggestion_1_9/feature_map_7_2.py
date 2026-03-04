import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithIntegratedControlledZAndDiametricalEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Integrated Controlled-Z and Diametrical Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 non-overlapping blocks of 8 features each.
    Each block is encoded onto a separate qubit using fixed rotations. The circuit is constructed as follows:

      1. U_enc1: For each qubit, encode the block using a sequence of RZ and RY rotations with scaling constants beta and alpha.
         For each of the 8 features in the block:
             - RZ rotation with angle beta * feature
             - RY rotation with angle alpha * feature

      2. U_ring: Apply a cyclic ring entanglement layer by connecting each qubit to its immediate neighbor using CNOT gates.
         For each qubit q, apply a CNOT from qubit q to qubit (q+1) mod n_qubits.

      3. U_enc2: Reapply encoding to each qubit with a different set of rotation parameters (beta_prime and alpha_prime).
         For each feature in the block:
             - RZ rotation with angle beta_prime * feature
             - RY rotation with angle alpha_prime * feature

      4. U_CZ: Apply a controlled-phase entanglement layer using controlled-Z (CZ) gates.
         For each qubit q, apply a CZ gate between qubit q and qubit (q+3) mod n_qubits.

      5. U_cross: Introduce diametrical cross entanglement by coupling qubits that are opposite in the register.
         For qubits 0 to (n_qubits/2 - 1), apply a CNOT gate from qubit q to qubit (q + n_qubits/2) mod n_qubits.

    The overall circuit is given by:
        |Φ(x)⟩ = U_cross · U_CZ · U_enc2 · U_ring · U_enc1 |0⟩^(⊗ n_qubits)

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        alpha (float, optional): Scaling constant for RY rotations in the first encoding stage. Default is 0.5.
        beta (float, optional): Scaling constant for RZ rotations in the first encoding stage. Default is 0.3.
        alpha_prime (float, optional): Scaling constant for RY rotations in the second encoding stage. Default is 0.6.
        beta_prime (float, optional): Scaling constant for RZ rotations in the second encoding stage. Default is 0.4.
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
        Constructs the quantum circuit for the feature map.

        The 80-dimensional input x is divided into n_qubits blocks (each of size 8) and encoded onto each qubit.
        The circuit applies two rounds of encoding (U_enc1 and U_enc2) interleaved with entanglement layers:
        a cyclic ring entanglement, a controlled-Z entanglement and a diametrical cross entanglement.

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized between 0.0 and 1.0.
        """
        # Verify that the input length is divisible by the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")
        
        block_size: int = len(x) // self.n_qubits  # Each qubit encodes block_size features (should be 8 for 80-dim input)

        # U_enc1: First encoding stage
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement using CNOT gates between adjacent qubits
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage with different rotation parameters
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_CZ: Controlled-phase entanglement layer using CZ gates
        for q in range(self.n_qubits):
            partner = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, partner])

        # U_cross: Diametrical cross-entanglement layer connecting qubits with their opposite counterparts
        half = self.n_qubits // 2
        for q in range(half):
            opposite = (q + half) % self.n_qubits
            qml.CNOT(wires=[q, opposite])

        # End of feature map circuit
