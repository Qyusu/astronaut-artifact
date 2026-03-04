import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedDualPermutationOverlappingBlockFeatureMapV8(BaseFeatureMap):
    """Enhanced Dual-Permutation Overlapping Block Feature Map V8

    This feature map encodes an 80-dimensional input vector into a quantum circuit that
    is designed to run on a 10-qubit simulator (although it does not inherently depend
    on the number of qubits). The encoding process is as follows:

      1. All qubits are initialized into a uniform superposition using Hadamard gates.
      2. Each qubit q is assigned a primary block of 8 features (from the 80-dimensional input),
         which are encoded using rotations with fixed angles (theta = pi * x). For the primary block,
         odd-numbered features (1st, 3rd, etc.) are encoded with Rz rotations and even-numbered
         features with Ry rotations.
      3. Each qubit also encodes two overlapping blocks via Rx rotations:
           - A forward overlapping block of 4 features taken from the subsequent section (using modulo
             wrapping).
           - A backward overlapping block of 4 features taken from the preceding segment (using modulo
             wrapping).
      4. A first permutation layer is applied, realized as a cyclic right shift via SWAP operations.
      5. A secondary (fixed) permutation layer is then applied, here implemented as pairwise SWAPs.
      6. A local entanglement layer is applied using a ring of CNOT gates connecting each qubit to its
         neighbour (with wrap-around).
      7. Finally, a global entanglement layer is applied using CZ gates between every pair of qubits.

    The full circuit is constructed as:
      U(x) = U_global · U_ring · U_perm2 · U_perm1 · (⊗₍q₌₁₎¹⁰ [U_bwd^(q)(x) U_fwd^(q)(x) U_primary^(q)(x)]) · (H^⊗10)

    Quantum kernel can be defined via:
      K(x, x') = |⟨0| U†(x) U(x') |0⟩|²

    Note: All rotation angles are scaled by a factor (default π), and the circuit uses fixed, non-trainable
          encodings.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Enhanced Dual-Permutation Overlapping Block Feature Map V8.

        Args:
            n_qubits (int): Number of qubits. The design assumes 10 qubits for the 80-dimensional input, but
                            the encoding is defined independent of n_qubits using a round-robin strategy.
            scale (float, optional): Scaling factor for rotation angles (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Dual-Permutation Overlapping Block Feature Map V8.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Initialize all qubits in uniform superposition
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Local encoding on each qubit
        # Each qubit encodes three blocks: primary (8 features), forward (4 features), and backward (4 features)
        for q in range(self.n_qubits):
            # Primary Block: features [8*q, 8*q+7]
            for k in range(8):
                idx = 8 * q + k
                angle = self.scale * x[idx]
                # Use Rz for odd-numbered features (k+1 odd) and Ry for even-numbered features (k+1 even)
                if ((k + 1) % 2) == 1:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Forward Overlapping Block: 4 features from the subsequent segment (with modulo wrapping)
            # For j from 1 to 4, index = (8*(q+1) + j - 1) mod 80
            for j in range(1, 5):
                idx = (8 * (q + 1) + j - 1) % 80
                angle = self.scale * x[idx]
                qml.RX(phi=angle, wires=[q])

            # Backward Overlapping Block: 4 features from the preceding segment (with modulo wrapping)
            # For j from 1 to 4, index = (8*(q+1) - j - 1) mod 80
            for j in range(1, 5):
                idx = (8 * (q + 1) - j - 1) % 80
                angle = self.scale * x[idx]
                qml.RX(phi=angle, wires=[q])

        # Step 3: First Permutation Layer: Cyclic permutation via SWAPs (right shift by one)
        # We perform sequential SWAPs from the last qubit down to the first qubit
        for i in reversed(range(1, self.n_qubits)):
            qml.SWAP(wires=[i, i - 1])

        # Step 4: Secondary Permutation Layer: Fixed permutation via pairwise SWAPs
        # Swap qubits in pairs: (0,1), (2,3), (4,5), ...
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.SWAP(wires=[i, i + 1])

        # Step 5: Local Entanglement Layer: Ring of CNOT gates connecting each qubit to its neighbor
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 6: Global Entanglement Layer: Apply CZ gates between every pair of qubits
        for q in range(self.n_qubits):
            for p in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, p])
