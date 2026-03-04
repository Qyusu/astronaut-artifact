import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterlacedDualStageEntanglementQuadrupleHadamardFeatureMap(BaseFeatureMap):
    """
    Interlaced Dual-Stage Entanglement with Quadruple Hadamard Layers feature map.

    This feature map splits an 80-dimensional input vector (after PCA reduction) into two branches:
      - Branch A contains the 40 odd-indexed features, and
      - Branch B contains the 40 even-indexed features.

    Each of the n_qubits qubits (typically 10) is assigned 4 features from Branch A and 4 features from Branch B.
    For the encoding step on each qubit q:
      * Branch A is encoded using the fixed cyclic rotation sequence: [R_z, R_x, R_z, R_x],
        with rotation angles given by π multiplied by the corresponding feature value.
      * Branch B is encoded using the complementary sequence: [R_x, R_z, R_x, R_z].

    After local encoding, the circuit applies the following layers in sequence:
      1. H₁: An initial global Hadamard layer to create a uniform superposition.
      2. U_global1: A global entanglement layer using CZ gates connecting every pair of qubits.
      3. H₂: A second Hadamard layer to further disperse amplitudes.
      4. U_ring: A cyclic (ring) entanglement layer that connects each qubit with its neighbor (in a ring structure).
      5. H₃: A third Hadamard layer reinforcing the local entanglement.
      6. U_global2: A second global entanglement layer using CZ gates connecting all qubit pairs.
      7. H₄: A terminal Hadamard layer to finalize the quantum state.

    The overall circuit is given by:

      |Φ(x)⟩ = H₄ · U_global2 · H₃ · U_ring · H₂ · U_global1 · H₁ · ⨂₍q=1₎ⁿ [ (∏ₖ₌₁⁴ R_a(π · x_odd(q,k)) ) ⊗ (∏ₖ₌₁⁴ R_b(π · x_even(q,k)) ) ] |0⟩^(⊗n),

    where a = {R_z, R_x, R_z, R_x} and b = {R_x, R_z, R_x, R_z}.
    Note: The input vector x must have length 8 * n_qubits (typically 80 for 10 qubits).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the feature map with the specified number of qubits.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional feature vector, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The circuit performs the following steps:
          1. Validate that the input vector x has 8 * n_qubits features.
          2. Split x into two branches:
                - Branch A: odd-indexed features (x[0], x[2], ...), total 40 features.
                - Branch B: even-indexed features (x[1], x[3], ...), total 40 features.
          3. For each qubit q (from 0 to n_qubits-1):
                - Encode 4 features from Branch A using the rotation sequence: [R_z, R_x, R_z, R_x].
                - Encode 4 features from Branch B using the rotation sequence: [R_x, R_z, R_x, R_z].
          4. Apply H₁: Initial Hadamard layer on all qubits.
          5. Apply U_global1: Complete global entanglement using CZ gates between every pair of qubits.
          6. Apply H₂: Second Hadamard layer on all qubits.
          7. Apply U_ring: Ring entanglement by connecting each qubit with its neighbor in a cyclic manner.
          8. Apply H₃: Third Hadamard layer on all qubits.
          9. Apply U_global2: Second global entanglement using CZ gates on every qubit pair.
         10. Apply H₄: Terminal Hadamard layer on all qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {x.shape[0]}.")

        # Split the input x into two branches
        # Branch A: odd-indexed features (0-indexed even positions)
        # Branch B: even-indexed features (0-indexed odd positions)
        branch_A: np.ndarray = x[0::2]  # 40 features
        branch_B: np.ndarray = x[1::2]  # 40 features

        # Step 1: Encode local features on each qubit
        for q in range(self.n_qubits):
            # Extract 4 features for Branch A for qubit q
            start_A: int = 4 * q
            end_A: int = start_A + 4
            features_A: np.ndarray = branch_A[start_A:end_A]
            # Branch A rotation sequence: [R_z, R_x, R_z, R_x]
            rotations_A = [qml.RZ, qml.RX, qml.RZ, qml.RX]
            for feature, op in zip(features_A, rotations_A):
                angle: float = np.pi * feature
                op(phi=angle, wires=[q])

            # Extract 4 features for Branch B for qubit q
            start_B: int = 4 * q
            end_B: int = start_B + 4
            features_B: np.ndarray = branch_B[start_B:end_B]
            # Branch B rotation sequence: [R_x, R_z, R_x, R_z]
            rotations_B = [qml.RX, qml.RZ, qml.RX, qml.RZ]
            for feature, op in zip(features_B, rotations_B):
                angle: float = np.pi * feature
                op(phi=angle, wires=[q])

        # Step 2: Apply initial global Hadamard layer (H₁) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 3: Apply first global entanglement layer (U_global1) using CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Step 4: Apply second Hadamard layer (H₂) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 5: Apply ring entanglement (U_ring) by connecting each qubit to its neighbor in a cyclic manner
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 6: Apply third Hadamard layer (H₃) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 7: Apply second global entanglement layer (U_global2) using CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Step 8: Apply terminal Hadamard layer (H₄) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
