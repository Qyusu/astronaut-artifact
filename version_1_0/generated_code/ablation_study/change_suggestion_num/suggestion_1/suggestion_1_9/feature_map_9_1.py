import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithPostSecondEncodingCZSymmetricAndDiametricalCrossEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Post-Second-Encoding CZ, Symmetric, and Diametrical Cross Entanglement Feature Map.
    
    This feature map implements the following unitary transformation on an 80-dimensional input vector
    (partitioned into 10 blocks of 8 features each) corresponding to a 10-qubit system:
    
    |Φ(x)⟩ = U_cross · U_sym · U_CZ · U_enc2 · U_ring · U_enc1 |0⟩^(⊗10),
    
    where:
      U_enc1  = ⨂_(q=1)^(10) ∏_(k=1)^(8) [ Rz(β * x[8(q-1)+k])  ·  Ry(α * x[8(q-1)+k]) ],
      U_ring  = ∏_(q=1)^(10) CNOT(q, (q+1) mod 10),
      U_enc2  = ⨂_(q=1)^(10) ∏_(k=1)^(8) [ Rz(β' * x[8(q-1)+k]) ·  Ry(α' * x[8(q-1)+k]) ],
      U_CZ    = ∏_(q=1)^(10) CZ(q, (q+3) mod 10),
      U_sym   = ∏_(q=1)^(10) [ CNOT(q, (q+1) mod 10) · CNOT(q, (q-1) mod 10) ],
      U_cross = ∏_(q=1)^(5) CNOT(q, (q+5) mod 10).
    
    Hyperparameters:
      n_qubits    : Number of qubits (for an 80-dimensional input, n_qubits must be 10).
      alpha       : Scaling constant for Ry rotations in the first encoding stage (default: 0.5).
      beta        : Scaling constant for Rz rotations in the first encoding stage (default: 0.3).
      alpha_prime : Scaling constant for Ry rotations in the second encoding stage (default: 0.6).
      beta_prime  : Scaling constant for Rz rotations in the second encoding stage (default: 0.4).
    
    Note: The ordering of operations is critical to preserve localized and global correlations without premature mixing.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3, alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        """Initialize the feature map with the specified hyperparameters."""
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The circuit is organized in the following stages:

          1. U_enc1: First encoding stage. For each qubit, partition the input into blocks and apply:
                      - Rz with angle (beta * feature)
                      - Ry with angle (alpha * feature)

          2. U_ring: Apply cyclic ring entanglement using CNOT gates connecting each qubit
                     to its immediate neighbor (q, (q+1) mod n_qubits).

          3. U_enc2: Second encoding stage. For each qubit, re-encode using the same block structure with:
                      - Rz with angle (beta_prime * feature)
                      - Ry with angle (alpha_prime * feature)

          4. U_CZ: Post-second-encoding entanglement layer using Controlled-Z gates connecting each qubit
                   to its (q+3) mod n_qubits neighbor.

          5. U_sym: Symmetric entanglement layer. For each qubit, apply bidirectional CNOT gates to
                    its right and left neighbors.

          6. U_cross: Diametrical cross-entanglement layer connecting qubits with their opposite partner
                      (for a 10-qubit system, connect qubit q with qubit (q+5) mod n_qubits for q in 0 to 4).

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized in [0, 1].
        """
        # Verify that the input length is divisible by the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # For an 80-dimensional input, block_size should be 8

        # U_enc1: First encoding stage using Rz and Ry rotations
        for q in range(self.n_qubits):
            features = x[q * block_size : (q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement via CNOT gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage with updated rotation parameters
        for q in range(self.n_qubits):
            features = x[q * block_size : (q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_CZ: Post-second encoding controlled-phase (CZ) entanglement layer
        for q in range(self.n_qubits):
            target_q = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, target_q])

        # U_sym: Symmetric entanglement layer connecting each qubit with its left and right neighbors
        for q in range(self.n_qubits):
            right_q = (q + 1) % self.n_qubits
            left_q = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, right_q])
            qml.CNOT(wires=[q, left_q])

        # U_cross: Diametrical cross-entanglement connecting each qubit with its opposite partner
        half = self.n_qubits // 2
        for q in range(half):
            opposite_q = (q + half) % self.n_qubits
            qml.CNOT(wires=[q, opposite_q])

        # End of feature map circuit
