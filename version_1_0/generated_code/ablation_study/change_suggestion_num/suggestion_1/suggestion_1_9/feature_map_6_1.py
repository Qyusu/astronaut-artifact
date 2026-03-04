import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithSymmetricAndDiametricalCrossEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Layer Encoding with Symmetric and Diametrical Cross Entanglement Feature Map.

    This feature map divides an 80-dimensional input into 10 non-overlapping blocks (8 features per qubit).
    The circuit applies the following sequence:
      1. U_enc1: For each qubit, apply sequential RY and RZ rotations with scaling parameters 'alpha' and 'beta'.
      2. U_ring: A cyclic ring entanglement layer is created by applying CNOT gates from qubit i to qubit (i+1) mod n_qubits.
      3. U_enc2: A second encoding stage applies another round of RY and RZ rotations with parameters 'alpha_prime' and 'beta_prime'.
      4. U_sym: A symmetric entanglement layer couples each qubit with its immediate neighbors using bidirectional CNOT gates.
      5. U_cross: A diametrical cross entanglement layer connects each qubit to its diametrically opposite qubit (i.e. (i+5) mod n_qubits),
                  enhancing global feature correlations.

    The final state is given by:
      |Φ(x)> = U_cross · U_sym · U_enc2 · U_ring · U_enc1 |0>^(⊗ n_qubits)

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
        """Creates the quantum circuit for the Dual-Layer Encoding with Symmetric and Diametrical Cross Entanglement feature map.

        The circuit is constructed as follows:
          1. U_enc1: Each qubit is encoded with sequential RY and RZ rotations using parameters (alpha, beta) on its block of 8 features.
          2. U_ring: A cyclic ring entanglement layer is applied by connecting qubit q to qubit (q+1) mod n_qubits via CNOT gates.
          3. U_enc2: A second encoding stage is applied similar to U_enc1 but with parameters (alpha_prime, beta_prime).
          4. U_sym: A symmetric entanglement layer is applied by coupling each qubit to its immediate neighbors in both directions.
          5. U_cross: A diametrical cross-entanglement layer connects each qubit in the first half of the system to its diametrically opposite qubit.

        Args:
            x (np.ndarray): Input data array of shape (80,), with values normalized to [0, 1].
        """
        # Check if input length is divisible by the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # Number of features per qubit

        # First encoding stage: U_enc1
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                # Apply RY rotation with angle scaled by alpha
                qml.RY(phi=self.alpha * feature, wires=[q])
                # Apply RZ rotation with angle scaled by beta
                qml.RZ(phi=self.beta * feature, wires=[q])

        # Cyclic ring entanglement: U_ring
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # Second encoding stage: U_enc2
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                # Apply RY rotation with angle scaled by alpha_prime
                qml.RY(phi=self.alpha_prime * feature, wires=[q])
                # Apply RZ rotation with angle scaled by beta_prime
                qml.RZ(phi=self.beta_prime * feature, wires=[q])

        # Symmetric entanglement: U_sym
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            prev_q = (q - 1) % self.n_qubits
            # Entangle with the next neighbor
            qml.CNOT(wires=[q, next_q])
            # Entangle with the previous neighbor
            qml.CNOT(wires=[q, prev_q])

        # Diametrical cross entanglement: U_cross
        # For a 10-qubit ring, connect qubit q with qubit (q+5) mod 10 for q in [0, 4]
        for q in range(self.n_qubits // 2):
            diametrical_q = (q + self.n_qubits // 2) % self.n_qubits
            qml.CNOT(wires=[q, diametrical_q])

        # End of feature map circuit
