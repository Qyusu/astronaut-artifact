import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicFeatureMapWithInterleavedDataShufflingV6(BaseFeatureMap):
    """Cyclic Feature Map with Interleaved Data-Shuffling V6.

    This feature map encodes an 80-dimensional input (pre-normalized to [0,1]) into a 10-qubit circuit
    using a two-cycle encoding interleaved with entanglement and fixed permutation layers.

    The circuit is built as follows:
      1. Initialization: Apply Hadamard gates on all qubits to create a uniform superposition.

      2. Cycle 1 Encoding (U_cycle1):
         For each feature i (i = 1,...,80), assign it to qubit q = (i mod 10) where the index conversion
         from Python's 0-indexing is q = (i % 10) with i in 0,...,79. Use the linear rotation rule:
             θ = π * x[i]
         and rotate about:
             - R_x for odd-indexed features (i+1 is odd)
             - R_z for even-indexed features (i+1 is even)

      3. Ring Entanglement (U_ring):
         Apply a CNOT from each qubit to its immediate neighbor in a ring topology.

      4. Permutation Layer (U_perm):
         Apply fixed SWAP operations to redistribute qubit data. For a 10-qubit system, the swaps are:
             SWAP(qubit 1, qubit 6), SWAP(qubit 2, qubit 7), SWAP(qubit 3, qubit 8),
             SWAP(qubit 4, qubit 9), SWAP(qubit 5, qubit 10).
         In 0-indexed notation these correspond to swaps between wires:
             (0, 5), (1, 6), (2, 7), (3, 8), (4, 9).

      5. Cycle 2 Encoding (U_cycle2):
         Re-encode the same 80 features in a round-robin fashion to the qubits but with the rotation axes swapped
         relative to Cycle 1, i.e., for each feature i:
             - Use R_z for odd-indexed features (i+1 odd)
             - Use R_x for even-indexed features (i+1 even)

      6. Cross Entanglement (U_cross):
         Apply a CZ gate between each qubit and the qubit offset by 5 positions (using modulo arithmetic).

    The full circuit is implemented as:
      H^(⊗10) → U_cycle1(x) → U_ring → U_perm → U_cycle2(x) → U_cross

    Quantum kernel:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Cyclic Feature Map with Interleaved Data-Shuffling V6.

        Args:
            n_qubits (int): Number of qubits. (This feature map is designed for a 10-qubit system.)
            scale (float, optional): Scaling factor for rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale
        
        # For the permutation layer, this design presumes a 10-qubit system.
        if self.n_qubits != 10:
            raise ValueError("CyclicFeatureMapWithInterleavedDataShufflingV6 requires exactly 10 qubits.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Feature Map with Interleaved Data-Shuffling V6.

        The circuit applies the following operations sequentially:
          1. Hadamard gates on all qubits to establish a uniform superposition.
          2. Cycle 1 Encoding: For each feature i (0-indexed) in x, apply either R_x or R_z on wire (i mod 10).
             - If (i+1) is odd, use R_x; if (i+1) is even, use R_z.
          3. Ring Entanglement: Apply a CNOT gate from each qubit to its neighbor in a ring.
          4. Permutation Layer: Apply fixed SWAP operations to redistribute qubit data:
             SWAP wires (0,5), (1,6), (2,7), (3,8), (4,9).
          5. Cycle 2 Encoding: Re-encode the 80 features with swapped rotation axes:
             - If (i+1) is odd, use R_z; if (i+1) is even, use R_x.
          6. Cross Entanglement: Apply a CZ gate between each qubit and the qubit offset by 5 positions.

        Args:
            x (np.ndarray): Input vector of shape (80,) with values normalized to [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Initialization - Apply Hadamard gate on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Cycle 1 Encoding - Distribute the 80 features in a round-robin manner
        # For i from 0 to 79, assign feature x[i] to qubit q = i mod 10
        # Use R_x for odd-indexed features (i+1 odd), and R_z for even-indexed features (i+1 even)
        for i in range(80):
            target_wire = i % self.n_qubits
            angle = self.scale * x[i]
            if ((i + 1) % 2) == 0:
                # (i+1) even -> use R_z rotation
                qml.RZ(phi=angle, wires=[target_wire])
            else:
                # (i+1) odd -> use R_x rotation
                qml.RX(phi=angle, wires=[target_wire])

        # Step 3: Ring Entanglement - Apply CNOT gates in a ring topology
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 4: Permutation Layer - Apply fixed SWAP operations to reshuffle the qubits
        # For a 10-qubit system, perform the following swaps:
        # Swap wires (0,5), (1,6), (2,7), (3,8), (4,9)
        swap_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for pair in swap_pairs:
            qml.SWAP(wires=[pair[0], pair[1]])

        # Step 5: Cycle 2 Encoding - Re-encode the features with swapped rotation axes
        # Now use R_z for odd-indexed features and R_x for even-indexed features
        for i in range(80):
            target_wire = i % self.n_qubits
            angle = self.scale * x[i]
            if ((i + 1) % 2) == 0:
                # (i+1) even -> use R_x rotation in Cycle 2
                qml.RX(phi=angle, wires=[target_wire])
            else:
                # (i+1) odd -> use R_z rotation in Cycle 2
                qml.RZ(phi=angle, wires=[target_wire])

        # Step 6: Cross Entanglement - Apply CZ gates connecting each qubit with the qubit offset by 5
        for q in range(self.n_qubits):
            target = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, target])
