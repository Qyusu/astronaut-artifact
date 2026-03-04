import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualBranchCombinedRingStarGlobalEntanglementTripleHadamardFeatureMap(BaseFeatureMap):
    """
    Dual-Branch with Combined Ring-Star Global Entanglement and Triple Hadamard Layers feature map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into a quantum state on n_qubits qubits.
    The 80 features are divided into two complementary branches:
      - Branch A: the 40 odd-indexed features (interpreted as features at positions 1, 3, 5, ... in one-indexing, corresponding to indices 0, 2, 4, ... in 0-indexing).
      - Branch B: the 40 even-indexed features (corresponding to indices 1, 3, 5, ... in 0-indexing).

    Each qubit is assigned 4 features from Branch A and 4 features from Branch B. The encoding rotations are applied
    as follows:
      - For Branch A, the rotation order is: R_z, R_x, R_z, R_x.
      - For Branch B, the rotation order is: R_x, R_z, R_x, R_z.
    Each rotation is performed with an angle of π multiplied by the corresponding normalized feature value.

    After encoding, three layers of Hadamard gates (H₁, H₂, H₃) are applied interleaved with entanglement layers:
      1. H₁: a global Hadamard is applied on all qubits.
      2. Combined entanglement layer: includes
           - U_ring: a ring entanglement connecting each qubit to its cyclic neighbor via CZ gates.
           - U_star: a star entanglement where a designated hub qubit (qubit 5 in one-indexing, i.e. wire 4 in 0-indexing) is entangled with every other qubit.
      3. H₂: a second global Hadamard layer applied on all qubits.
      4. U_global: a complete global entanglement layer applying CZ gates between every pair of qubits.
      5. H₃: a final global Hadamard layer applied on all qubits.

    The overall circuit is given by:
      |Φ(x)⟩ = H₃ · U_global · H₂ · (U_ring · U_star) · H₁ · [ ⊗₍q=1₎^(n_qubits) ( ∏ₖ₌₁⁴ Rₐ(π·x_{odd(q,k)})  · ∏ₖ₌₁⁴ R_b(π·x_{even(q,k)}) ) ] |0⟩^(⊗ n_qubits),
    where the rotations Rₐ and R_b follow the orders given above.

    Note: The input vector x must have length 8 * n_qubits (80 for a 10-qubit system).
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

        The circuit executes the following steps:
          1. Validate the input dimension (expected: 8 * n_qubits features).
          2. Split the 80 features into Branch A (odd-indexed features) and Branch B (even-indexed features).
          3. For each qubit q, assign 4 features from Branch A and 4 from Branch B, and apply a fixed rotation sequence:
                - Branch A with order: R_z, R_x, R_z, R_x.
                - Branch B with order: R_x, R_z, R_x, R_z.
             Each rotation uses an angle = π * (feature value).
          4. Apply the first Hadamard layer (H₁) on all qubits.
          5. Apply the combined entanglement layer:
                - U_ring: For each qubit, apply a CZ gate with its cyclic neighbor.
                - U_star: Designate a hub qubit (qubit 5 in one-indexing, i.e. wire 4 in 0-indexing) and apply CZ gates between the hub and every other qubit.
          6. Apply the second Hadamard layer (H₂) on all qubits.
          7. Apply the global entanglement layer (U_global) by applying CZ gates between every pair of qubits.
          8. Apply the final Hadamard layer (H₃) on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {x.shape[0]}.")

        # Step 1: Split x into Branch A (odd-indexed features) and Branch B (even-indexed features).
        # Here, odd-indexed features refer to elements at positions 0, 2, 4, ... in x (corresponding to 1-indexed odd positions).
        branch_a: np.ndarray = x[0::2]  # 40 features
        branch_b: np.ndarray = x[1::2]  # 40 features

        # Step 2: Data encoding on each qubit
        # Each qubit q gets 4 features from Branch A and 4 features from Branch B.
        for q in range(self.n_qubits):
            # Retrieve the 4 features for Branch A for qubit q
            a_features = branch_a[4 * q : 4 * (q + 1)]
            # Fixed rotation order for Branch A: [R_z, R_x, R_z, R_x]
            for k, rotation in enumerate([qml.RZ, qml.RX, qml.RZ, qml.RX]):
                angle: float = np.pi * a_features[k]
                rotation(phi=angle, wires=[q])

            # Retrieve the 4 features for Branch B for qubit q
            b_features = branch_b[4 * q : 4 * (q + 1)]
            # Fixed rotation order for Branch B: [R_x, R_z, R_x, R_z]
            for k, rotation in enumerate([qml.RX, qml.RZ, qml.RX, qml.RZ]):
                angle: float = np.pi * b_features[k]
                rotation(phi=angle, wires=[q])

        # Step 3: Apply first global Hadamard layer (H₁) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 4: Combined entanglement layer (Ring + Star)
        # U_ring: Apply CZ gates between each qubit and its cyclic neighbor
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # U_star: Designate the hub qubit (qubit 5 in one-indexing corresponds to wire 4 in 0-indexing)
        hub: int = 4
        for q in range(self.n_qubits):
            if q != hub:
                qml.CZ(wires=[hub, q])

        # Step 5: Apply second global Hadamard layer (H₂) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 6: Global entanglement layer (U_global): Apply CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Step 7: Apply final global Hadamard layer (H₃) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
