import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualPermutationOverlappingBlockFeatureMapV7(BaseFeatureMap):
    """Dual-Permutation Overlapping Block Feature Map V7.

    This feature map encodes an 80-dimensional input vector (with values normalized to [0,1]) into a 10-qubit circuit.
    Each qubit is assigned a primary block of 8 features, and is further enriched with two overlapping blocks:
      - A forward block of 4 features (encoded with RX rotations).
      - A backward block of 4 features (encoded with RX rotations).
    The primary block uses a linear mapping θ = π * x, applying RZ for odd-indexed features (1st, 3rd, etc.) and RY for even-indexed features.
    After encoding, a permutation layer using SWAP gates (effecting a cyclic right shift) redistributes the qubit states.
    Finally, three consecutive entanglement layers are applied:
      1. A local ring entanglement using CNOT gates between neighboring qubits.
      2. An offset entanglement using CZ gates connecting each qubit to the qubit three positions ahead (modulo 10).
      3. A star entanglement linking qubit 0 to every other qubit via CNOT gates.

    Full circuit (applied in order):
      H^(⊗10) → [⊗_{q=1}^{10} ( U_primary^(q)(x) U_fwd^(q)(x) U_bwd^(q)(x) )] → U_perm → U_ring → U_offset → U_star

    Quantum kernel:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2

    Note:
      This implementation assumes the input vector has 80 features and is designed for a 10-qubit system.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Dual-Permutation Overlapping Block Feature Map V7.

        Args:
            n_qubits (int): Number of qubits. This feature map is designed for a 10-qubit system.
            scale (float, optional): Scaling factor for rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale
        
        # Since the design encodes an 80-dimensional vector with 8 primary features per qubit,
        # we require that the number of qubits is exactly 10.
        if self.n_qubits != 10:
            raise ValueError("Dual-Permutation Overlapping Block Feature Map V7 requires exactly 10 qubits.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Permutation Overlapping Block Feature Map V7.

        The circuit applies the following operations sequentially:
          1. Hadamard gates on all qubits to prepare a uniform superposition.
          2. For each qubit q (0-indexed), three encoding blocks are applied:
             a. Primary Block (8 features):
                For k=0,...,7, apply a rotation with angle = π*x[8*q+k],
                using RZ if (k+1) is odd and RY if (k+1) is even.
             b. Forward Block (4 features):
                For j=1,...,4, apply RX rotations with angle = π*x[((8*(q+1) + j - 1) mod 80)].
             c. Backward Block (4 features):
                For j=1,...,4, apply RX rotations with angle = π*x[((8*(q+1) - j - 1) mod 80)].
          3. Permutation Layer: Apply SWAP gates to effect a cyclic right shift of the qubit states.
             (Example sequence in 1-indexed notation: SWAP(1,2), SWAP(2,3), ..., SWAP(10,1)).
          4. Ring Entanglement: Apply CNOT gates from each qubit to its neighbor (with wrap-around).
          5. Offset Entanglement: Apply CZ gates connecting each qubit to the qubit three positions ahead (modulo 10).
          6. Star Entanglement: Apply CNOT gates from qubit 0 to all other qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized to [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        # Step 1: Initialize all qubits in a superposition state using Hadamard gates
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
            
        # Step 2: Encode classical features into quantum rotations on each qubit
        for q in range(self.n_qubits):
            # Primary Block: Use 8 features per qubit
            for k in range(8):
                feature_index = 8 * q + k  # Features from 0 to 79
                angle = self.scale * x[feature_index]
                # Use RZ for odd-indexed features (k+1 odd), RY for even-indexed features (k+1 even)
                if ((k + 1) % 2) == 1:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])
            
            # Forward Block: 4 features encoded with RX rotations
            # Feature index: (8*(q+1) + j - 1) mod 80, for j = 1,2,3,4
            for j in range(1, 5):
                forward_index = (8 * (q + 1) + j - 1) % 80
                angle = self.scale * x[forward_index]
                qml.RX(phi=angle, wires=[q])
            
            # Backward Block: 4 features encoded with RX rotations
            # Feature index: (8*(q+1) - j - 1) mod 80, for j = 1,2,3,4
            for j in range(1, 5):
                backward_index = (8 * (q + 1) - j - 1) % 80
                angle = self.scale * x[backward_index]
                qml.RX(phi=angle, wires=[q])
        
        # Step 3: Permutation Layer - Apply SWAP gates to perform a cyclic right shift
        # In 1-indexed notation, the swaps are: SWAP(1,2), SWAP(2,3), ..., SWAP(10,1).
        # Convert to 0-indexed: SWAP(0,1), SWAP(1,2), ..., SWAP(9,0).
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])
        qml.SWAP(wires=[self.n_qubits - 1, 0])
        
        # Step 4: Ring Entanglement - Apply CNOT gates between each qubit and its neighbor (with wrap-around)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Step 5: Offset Entanglement - Apply CZ gates connecting each qubit to the one three positions ahead
        for q in range(self.n_qubits):
            target = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Step 6: Star Entanglement - Connect qubit 0 to all other qubits via CNOT gates
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
