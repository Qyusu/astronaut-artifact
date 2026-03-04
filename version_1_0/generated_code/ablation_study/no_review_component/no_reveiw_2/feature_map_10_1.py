import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class NestedDualBranchInterleavedStarRingReflectiveGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Nested Dual-Branch with Interleaved Star-Ring and Reflective Global Entanglement feature map.

    This feature map encodes an 80-dimensional input into a quantum state on n_qubits qubits.
    The 80 features are divided into two branches:
      - Branch A holds 40 features taken from the even-indexed positions of the input (i.e., indices 0,2,...,78).
      - Branch B holds 40 features taken from the odd-indexed positions of the input (i.e., indices 1,3,...,79).
    Each of the 10 qubits is allocated 4 features from Branch A and 4 features from Branch B.

    Encoding on each qubit q (0-indexed) is performed as follows:
      1. From Branch A, apply 4 rotations in the fixed cyclic order: R_z, R_x, R_z, R_x with angles = π * feature_value.
      2. From Branch B, apply 4 rotations in the complementary order: R_x, R_z, R_x, R_z with angles = π * feature_value.
         (The rotations are applied sequentially on the same qubit, resulting in a non-trainable linear mapping.)

    After feature encoding, the following layers are applied:
      H1   : Initial global Hadamard layer (creates a uniform superposition).
      U_ring: Ring entanglement connecting each qubit with its immediate neighbor in a cyclic manner.
      U_star: Star entanglement with a designated hub. Here, we choose qubit 5 in 1-indexed notation as hub,
              which corresponds to wire 4 in 0-indexed notation. It is entangled with all other qubits.
      H2   : A second global Hadamard layer.
      U_reflect: Reflective entanglement connecting mirror qubit pairs:
                 (qubit 1,10), (2,9), (3,8), (4,7), (5,6) in 1-indexed notation or equivalently
                 (0,9), (1,8), (2,7), (3,6), (4,5) in 0-indexed notation.
      U_global: Global entanglement: complete all-to-all CZ connectivity among all qubits.
      H3   : Final global Hadamard layer.

    Overall, the circuit implements:
      |Φ(x)⟩ = H3 · U_global · H2 · U_reflect · (U_ring · U_star) · H1 · [encoding] |0⟩^(⊗10),
    where the encoding on each qubit is given by the sequential application of branch rotations:
      (R_a: R_z, R_x, R_z, R_x on Branch A) followed by (R_b: R_x, R_z, R_x, R_z on Branch B).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Nested Dual-Branch with Interleaved Star-Ring and Reflective Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input vector).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit executes the following steps:
          1. Validate the input x has 80 features.
          2. Split the 80 features into two branches:
               - Branch A: 40 features from even-indexed positions (indices 0,2,...,78).
               - Branch B: 40 features from odd-indexed positions (indices 1,3,...,79).
          3. For each qubit (total n_qubits = 10), allocate 4 features from each branch and encode them:
               - Apply the R_a sequence: [R_z, R_x, R_z, R_x] with angles π * feature.
               - Apply the R_b sequence: [R_x, R_z, R_x, R_z] with angles π * feature.
          4. Apply an initial global Hadamard layer H1 on all qubits.
          5. Apply U_ring: entangle each qubit with its cyclic neighbor via CZ.
          6. Apply U_star: use qubit 5 (hub, here wire 4 in 0-index) to entangle with all other qubits via CZ.
          7. Apply a second global Hadamard layer H2 on all qubits.
          8. Apply U_reflect: entangle mirror pairs (0,9), (1,8), (2,7), (3,6), (4,5) via CZ.
          9. Apply U_global: complete global entanglement among all qubits via all-to-all CZ.
         10. Apply the final global Hadamard layer H3 on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features: int = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector length {expected_features}, got {x.shape[0]}.")

        # Split the input vector into two branches.
        # Note: Here we assume that features are ordered such that indices 0,2,4,... are assigned to Branch A
        # and indices 1,3,5,... are assigned to Branch B.
        branch_A: np.ndarray = x[::2]   # 40 features
        branch_B: np.ndarray = x[1::2]   # 40 features

        # Encoding: each qubit gets 4 features from Branch A and 4 from Branch B.
        for q in range(self.n_qubits):
            # Extract 4 features for the current qubit from each branch
            features_A = branch_A[4 * q : 4 * (q + 1)]
            features_B = branch_B[4 * q : 4 * (q + 1)]

            # Define rotation orders for the two branches
            # For Branch A: fixed cyclic order: R_z, R_x, R_z, R_x
            rotations_A = [qml.RZ, qml.RX, qml.RZ, qml.RX]

            # For Branch B: complementary order: R_x, R_z, R_x, R_z
            rotations_B = [qml.RX, qml.RZ, qml.RX, qml.RZ]

            # Apply Branch A rotations
            for k, rotation in enumerate(rotations_A):
                angle: float = np.pi * features_A[k]
                rotation(phi=angle, wires=[q])

            # Apply Branch B rotations
            for k, rotation in enumerate(rotations_B):
                angle: float = np.pi * features_B[k]
                rotation(phi=angle, wires=[q])

        # Step 4: Apply initial global Hadamard layer (H1)
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 5: U_ring - Ring entanglement: each qubit is entangled with its immediate neighbor in a cyclic manner
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 6: U_star - Star entanglement: designate a hub and entangle it with all other qubits
        # According to the formula, the hub is qubit 5 in 1-indexed notation, which corresponds to wire 4 in 0-indexed notation
        hub: int = 4
        for q in range(self.n_qubits):
            if q != hub:
                qml.CZ(wires=[hub, q])

        # Step 7: Apply second global Hadamard layer (H2)
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 8: U_reflect - Reflective entanglement: connect mirror qubit pairs
        # Mirror pairs in 0-indexed notation: (0,9), (1,8), (2,7), (3,6), (4,5)
        mirror_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        for (i, j) in mirror_pairs:
            qml.CZ(wires=[i, j])

        # Step 9: U_global - Complete global entanglement: all-to-all connectivity via CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Step 10: Apply final global Hadamard layer (H3)
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
