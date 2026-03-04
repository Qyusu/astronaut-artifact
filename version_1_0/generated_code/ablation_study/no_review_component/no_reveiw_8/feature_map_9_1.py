import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ResidualOverlappingBlockFeatureMapV9(BaseFeatureMap):
    """Residual Overlapping Block Feature Map V9

    This feature map implements a residual overlapping block design. It is intended for an 80-dimensional input
    vector encoded on a 10-qubit simulator. The circuit is constructed as follows:

      1. Initialization: Apply Hadamard gates on all qubits to prepare a uniform superposition.

      2. Local Encoding per Qubit: For each qubit q (0-indexed):
         a. Primary Block: Encode 8 features using rotations with angle θ = π·x.
            - For the primary block of qubit q, features with indices 8*q to 8*q+7 are used.
            - For each feature, if its position (k+1) in the block is odd, apply an RZ rotation; if even, apply an RY rotation.
         b. Forward Overlapping Block: Encode 4 features from subsequent indices with modulo wrapping using RX rotations.
            - For j from 1 to 4, use the feature at index ((8*(q+1) + j - 1) mod 80).
         c. Backward Overlapping Block: Encode 4 features from preceding indices with modulo wrapping using RX rotations.
            - For j from 1 to 4, use the feature at index ((8*(q+1) - j - 1) mod 80).

      3. Permutation Layers:
         a. U_perm1: A cyclic permutation implemented via a series of SWAP gates (cyclic right shift by one).
         b. U_perm2: A secondary fixed permutation implemented via pairwise SWAP operations.

      4. Entanglement Layers:
         a. U_ring: Local ring entanglement by applying CNOT gates between adjacent qubits (with wrap-around).
         b. U_offset: Offset entanglement by applying CZ gates between each qubit and the qubit 3 positions ahead (modulo wrapping).
         c. U_global: Complete global entanglement using CZ gates over every pair of qubits.
         d. U_star: Star entanglement that couples a designated central qubit (qubit 0) to all others via CNOT gates.

    The full circuit is given by:
      U(x) = U_star · U_global · U_offset · U_ring · U_perm2 · U_perm1 · [⊗_{q=1}^{10}(U_bwd^(q)(x) U_fwd^(q)(x) U_primary^(q)(x))] · (H^⊗10)

    Note: All rotation angles are scaled by π and the input x is assumed to have values in [0, 1].
    """

    def __init__(self, n_qubits: int, scale: float = np.pi, primary_block_size: int = 8, overlap_block_size: int = 4, offset: int = 3) -> None:
        """Initialize the Residual Overlapping Block Feature Map V9.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits * primary_block_size should equal 80 (typically 10 qubits).
            scale (float, optional): Scaling factor for rotation angles. Default is π.
            primary_block_size (int, optional): Number of features in the primary block per qubit. Default is 8.
            overlap_block_size (int, optional): Number of features in each overlapping (forward/backward) block per qubit. Default is 4.
            offset (int, optional): Offset for the offset entanglement layer. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale
        self.primary_block_size: int = primary_block_size
        self.overlap_block_size: int = overlap_block_size
        self.offset: int = offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Residual Overlapping Block Feature Map V9.

        The circuit consists of the following steps:
          1. Apply Hadamard gates on all qubits to create a uniform superposition.
          2. For each qubit, encode three blocks of features (primary, forward overlapping, backward overlapping) using fixed rotations:
             - Primary block: 8 features with RZ (if odd position) and RY (if even position) rotations.
             - Forward block: 4 features with RX rotations from subsequent indices (with modulo wrapping).
             - Backward block: 4 features with RX rotations from preceding indices (with modulo wrapping).
          3. Apply permutation layers (cyclic shift and pairwise swaps) to redistribute qubit assignments.
          4. Apply layered entanglement: local ring, offset, global, and star entanglement.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * primary_block_size,), typically (80,) with values in [0, 1].
        """
        total_features = self.n_qubits * self.primary_block_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input data must be a {total_features}-dimensional vector.")

        # Step 1: Initialization with Hadamard gates on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Local Feature Encoding per Qubit
        for q in range(self.n_qubits):
            # Primary Block Encoding: Use 8 features per qubit
            base_index = self.primary_block_size * q
            for k in range(self.primary_block_size):
                fid = base_index + k
                angle = self.scale * x[fid]
                # If (k+1) is odd, apply RZ; if even, apply RY
                if (k % 2) == 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Forward Overlapping Block Encoding: Use next 4 features (with modulo wrapping) via RX rotations
            for j in range(1, self.overlap_block_size + 1):
                fid = ((self.primary_block_size * (q + 1) + j - 1) % total_features)
                angle = self.scale * x[fid]
                qml.RX(phi=angle, wires=[q])

            # Backward Overlapping Block Encoding: Use previous 4 features (with modulo wrapping) via RX rotations
            for j in range(1, self.overlap_block_size + 1):
                fid = ((self.primary_block_size * (q + 1) - j - 1) % total_features)
                angle = self.scale * x[fid]
                qml.RX(phi=angle, wires=[q])

        # Step 3: First Permutation Layer (U_perm1): Cyclic permutation (right shift by one) via SWAP gates
        for i in reversed(range(1, self.n_qubits)):
            qml.SWAP(wires=[i - 1, i])

        # Step 4: Second Permutation Layer (U_perm2): Secondary fixed permutation via pairwise SWAPs
        for i in range(0, self.n_qubits - 1, 2):
            qml.SWAP(wires=[i, i + 1])

        # Step 5: Local Ring Entanglement (U_ring): Apply CNOT gates between adjacent qubits (with wrap-around)
        for q in range(self.n_qubits):
            qml.CNOT(wires=[q, (q + 1) % self.n_qubits])

        # Step 6: Offset Entanglement (U_offset): Apply CZ gates connecting each qubit with the qubit 'offset' positions ahead
        for q in range(self.n_qubits):
            qml.CZ(wires=[q, (q + self.offset) % self.n_qubits])

        # Step 7: Global Entanglement (U_global): Apply CZ gates between every pair of qubits
        for q in range(self.n_qubits):
            for p in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, p])

        # Step 8: Star Entanglement (U_star): Designate qubit 0 as central and couple it to all other qubits via CNOTs
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
