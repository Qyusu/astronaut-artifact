import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithPreSecondEncodingCZAndFinalSymmetricCrossEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Pre-Second-Encoding Controlled-Z and Final Symmetric & Cross Entanglement Feature Map.

    This feature map implements the following unitary transformation on an 80-dimensional input,
    partitioned into 10 blocks (8 features per block), corresponding to 10 qubits:

      |Φ(x)⟩ = U_cross · U_sym · U_enc2 · U_CZ · U_ring · U_enc1 |0⟩^(⊗10),

    where:
      U_enc1 = ⨂_(q=1)^(10) ∏_(k=1)^(8) [ Rz(β * x[8(q-1)+k]) · Ry(α * x[8(q-1)+k]) ],
      U_ring = ∏_(q=1)^(10) CNOT(q, (q+1) mod 10),
      U_CZ   = ∏_(q=1)^(10) CZ(q, (q+3) mod 10),
      U_enc2 = ⨂_(q=1)^(10) ∏_(k=1)^(8) [ Rz(β' * x[8(q-1)+k]) · Ry(α' * x[8(q-1)+k]) ],
      U_sym  = ∏_(q=1)^(10) [ CNOT(q, (q+1) mod 10) · CNOT(q, (q-1) mod 10) ],
      U_cross= ∏_(q=1)^(5) CNOT(q, (q+5) mod 10).

    The constants α, β, α' and β' scale the rotation angles in the respective encoding layers.
    This non-trainable, linear feature map leverages both local and non-local entanglement structures optimized for NISQ devices.

    Hyperparameters:
      n_qubits   : Number of qubits (for an 80-dimensional input, n_qubits must be 10).
      alpha      : Scaling constant for Ry rotations in the first encoding stage (default: 0.5).
      beta       : Scaling constant for Rz rotations in the first encoding stage (default: 0.3).
      alpha_prime: Scaling constant for Ry rotations in the second encoding stage (default: 0.6).
      beta_prime : Scaling constant for Rz rotations in the second encoding stage (default: 0.4).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3, alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The circuit is constructed in the following stages:

          1. U_enc1: For each qubit, encode 8 features (a block) using sequential rotations:
                    - Rz with angle (beta * feature)
                    - Ry with angle (alpha * feature)

          2. U_ring: Apply a cyclic ring entanglement using CNOT gates connecting each qubit to its right neighbor.

          3. U_CZ: Apply a Controlled-Z (CZ) layer connecting each qubit to its (q+3) mod n_qubits neighbor.

          4. U_enc2: Re-encode each qubit using the same block structure as in U_enc1, but with new parameters:
                    - Rz with angle (beta_prime * feature)
                    - Ry with angle (alpha_prime * feature)

          5. U_sym: Implement a symmetric entanglement layer by applying CNOT gates to both the right and left neighbors
                    for each qubit.

          6. U_cross: Create a diametrical cross-entanglement by connecting qubits with their opposite counterpart
                      (for a 10-qubit system, connect qubit q with qubit (q+5) for q in 0 to 4).

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized between 0.0 and 1.0.
        """
        # Ensure the input is correctly partitioned among the qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # For an 80-dimensional input, block_size should be 8

        # U_enc1: First encoding stage with Rz and Ry rotations
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement connecting each qubit to its immediate right neighbor
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_CZ: Pre-second-encoding entanglement layer using Controlled-Z gates connecting each qubit to its (q+3) neighbor
        for q in range(self.n_qubits):
            target_q = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, target_q])

        # U_enc2: Second encoding stage with updated rotation parameters
        for q in range(self.n_qubits):
            features = x[q * block_size:(q + 1) * block_size]
            for feature in features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_sym: Symmetric entanglement layer connecting each qubit with both its left and right neighbors via CNOT gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            prev_q = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
            qml.CNOT(wires=[q, prev_q])

        # U_cross: Diametrical cross-entanglement connecting each qubit with its opposite counterpart
        half = self.n_qubits // 2  # For 10 qubits, half is 5
        for q in range(half):
            opposite = (q + half) % self.n_qubits
            qml.CNOT(wires=[q, opposite])

        # End of feature map circuit
