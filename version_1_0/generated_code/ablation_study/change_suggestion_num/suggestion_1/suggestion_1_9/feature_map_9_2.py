import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithFinalCZEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Final CZ Entanglement Feature Map.

    This feature map constructs the quantum state
      |Φ(x)⟩ = U_CZ · U_cross · U_sym · U_enc2 · U_ring · U_enc1 |0⟩^(⊗n_qubits),
    where the 80-dimensional input (after PCA reduction) is partitioned into
    n_qubits non-overlapping blocks (for a 10-qubit system, each block is 8 features).

    The stages are defined as follows:
      U_enc1  = ⨂_(q=1)^(n_qubits) ∏_(k=1)^(block_size) [ Rz(β * x[block_index]) · Ry(α * x[block_index]) ],
      U_ring  = ∏_(q=1)^(n_qubits) CNOT(q, (q+1) mod n_qubits),
      U_enc2  = ⨂_(q=1)^(n_qubits) ∏_(k=1)^(block_size) [ Rz(β' * x[block_index]) · Ry(α' * x[block_index]) ],
      U_sym   = ∏_(q=1)^(n_qubits) [ CNOT(q, (q+1) mod n_qubits) · CNOT(q, (q-1) mod n_qubits) ],
      U_cross = ∏_(q=1)^(n_qubits/2) CNOT(q, (q+n_qubits/2) mod n_qubits),
      U_CZ    = ∏_(q=1)^(n_qubits) CZ(q, (q+3) mod n_qubits).

    Hyperparameters (provided as __init__ arguments):
      n_qubits    : Number of qubits (e.g., 10 for an 80-dimensional input).
      alpha       : Scaling constant for Ry rotations in the first encoding stage (default: 0.5).
      beta        : Scaling constant for Rz rotations in the first encoding stage (default: 0.3).
      alpha_prime : Scaling constant for Ry rotations in the second encoding stage (default: 0.6).
      beta_prime  : Scaling constant for Rz rotations in the second encoding stage (default: 0.4).
    
    Note: The rotation angles and entanglement patterns are designed to preserve localized
    information and integrate global phase correlations, with the final CZ layer deliberately
    breaking residual symmetry for enhanced feature representation.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3, alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        """Initialize the Dual-Layer Encoding with Final CZ Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (should match the block partitioning of the input).
            alpha (float, optional): Scaling for Ry in the first encoding stage. Defaults to 0.5.
            beta (float, optional): Scaling for Rz in the first encoding stage. Defaults to 0.3.
            alpha_prime (float, optional): Scaling for Ry in the second encoding stage. Defaults to 0.6.
            beta_prime (float, optional): Scaling for Rz in the second encoding stage. Defaults to 0.4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the dual-layer encoding with final CZ entanglement.

        The circuit applies the following sequence of operations:
          1. U_enc1: For each qubit, encode its block of features using Rz and Ry rotations with parameters
                     beta and alpha, respectively.
          2. U_ring: Entangle qubits in a cyclic ring using CNOT gates between adjacent qubits.
          3. U_enc2: Re-encode each qubit using a second set of rotations (with parameters beta_prime and alpha_prime).
          4. U_sym: Apply symmetric entanglement by coupling each qubit with its immediate neighbors (left and right) via CNOT gates.
          5. U_cross: Connect diametrically opposite qubits using CNOT gates to capture long-range correlations.
          6. U_CZ: Finally, apply controlled-phase (CZ) gates between each qubit and its (q+3) mod n_qubits neighbor
                   to inject global phase correlations.

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized in [0, 1].
        """
        # Verify that the input dimension is divisible by the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # For an 80-dimensional input, block_size should be 8
        
        # U_enc1: First encoding stage using Rz and Ry rotations for each block (qubit)
        for q in range(self.n_qubits):
            block_features = x[q * block_size : (q + 1) * block_size]
            for feature in block_features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement using CNOT gates between adjacent qubits
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage with fresh rotation parameters for each block
        for q in range(self.n_qubits):
            block_features = x[q * block_size : (q + 1) * block_size]
            for feature in block_features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_sym: Symmetric entanglement by applying bidirectional CNOT gates with immediate neighbors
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

        # U_CZ: Final controlled-phase entanglement layer connecting qubit q with qubit (q+3) mod n_qubits
        for q in range(self.n_qubits):
            target_q = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, target_q])

        # End of feature map construction
