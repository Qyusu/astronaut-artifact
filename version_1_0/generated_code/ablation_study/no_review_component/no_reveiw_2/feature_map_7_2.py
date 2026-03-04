import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualBranchCascadedGlobalRingEntanglementTripleHadamardFeatureMap(BaseFeatureMap):
    """
    Dual-Branch with Cascaded Global and Ring Entanglement and Triple Hadamard Layers feature map.

    This feature map divides an 80-dimensional input (obtained via PCA) into two complementary branches:
      - Branch A contains the 40 odd-indexed features (considering 1-indexing, these are features 1, 3, 5, ... , 79),
      - Branch B contains the 40 even-indexed features (features 2, 4, 6, ... , 80).

    Each of the 10 qubits receives 4 features from Branch A and 4 features from Branch B. The encoding is performed
    as follows on each qubit:
      * For Branch A, a fixed cyclic rotation sequence is applied: [Rz, Rx, Rz, Rx] with rotation angles π times
        the corresponding feature value.
      * For Branch B, a complementary sequence is applied: [Rx, Rz, Rx, Rz] with rotation angles also π times the
        corresponding feature value.

    After encoding, three Hadamard layers are applied at different stages:
      1. First Hadamard layer (H_first) to create uniform superposition.
      2. A middle Hadamard layer (H_mid) after a complete graph entanglement layer (U_complete), where CZ gates are
         applied between every pair of qubits, establishing global entanglement.
      3. A final Hadamard layer (H_final) after a ring entanglement (U_ring) layer, where each qubit is entangled
         with its neighbor in a cyclic fashion.

    The overall circuit is given by the formula:

        |Φ(x)⟩ = H_final · U_ring · H_mid · U_complete · H_first · ⨂_{q=1}^{10} [ (∏_{k=1}^{4} R_{a(k)}(π · x_{odd(q,k)}) ) ⊗
                                         (∏_{k=1}^{4} R_{b(k)}(π · x_{even(q,k)}) ) ] |0⟩^(⊗10),

    where U_complete = ∏_{i<j}^{10} CZ(i,j), U_ring = ∏_{q=1}^{10} CZ(q, (q mod 10) + 1),
          a(k) = {Rz, Rx, Rz, Rx} and b(k) = {Rx, Rz, Rx, Rz}.

    Note:
      - The input vector x must have a dimension of 8 * n_qubits (typically 80 for a 10-qubit simulator).
      - The odd-indexed and even-indexed features are determined by taking x[0::2] and x[1::2], respectively, assuming
        a 0-indexed Python array mapping to 1-indexed feature labels.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Dual-Branch feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, use n_qubits = 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Branch with Cascaded Global and Ring Entanglement and Triple Hadamard Layers feature map.

        The circuit performs the following steps:
          1. Validates that the input vector x has the correct number of features (8 * n_qubits).
          2. Splits x into two branches:
               - Branch A (odd-indexed features): x[0::2] resulting in 40 features.
               - Branch B (even-indexed features): x[1::2] resulting in 40 features.
          3. For each qubit q (from 0 to n_qubits-1):
               - Extracts 4 features from Branch A and applies the cyclic rotation sequence: Rz, Rx, Rz, Rx,
                 with each rotation angle equal to π * feature_value.
               - Extracts 4 features from Branch B and applies the complementary rotation sequence: Rx, Rz, Rx, Rz,
                 with each rotation angle equal to π * feature_value.
          4. Applies a first global Hadamard layer (H_first) on all qubits.
          5. Applies a complete graph entanglement layer (U_complete) using CZ gates on every pair of qubits.
          6. Applies a middle Hadamard layer (H_mid) on all qubits.
          7. Applies a ring entanglement layer (U_ring) by connecting each qubit to its neighbor in a cyclic fashion.
          8. Applies a final global Hadamard layer (H_final) on all qubits to complete the circuit.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {x.shape[0]}.")

        # Split the input x into two branches
        # Assuming x is 0-indexed, Branch A contains elements at indices 0,2,4,... and Branch B contains elements at indices 1,3,5,...
        branch_A: np.ndarray = x[0::2]  # 40 features from odd-indexed positions (1st, 3rd, ...)
        branch_B: np.ndarray = x[1::2]  # 40 features from even-indexed positions (2nd, 4th, ...)

        # For each qubit, assign 4 features from Branch A and 4 features from Branch B
        for q in range(self.n_qubits):
            # Determine the four features for Branch A for qubit q
            start_A: int = 4 * q
            end_A: int = start_A + 4
            features_A: np.ndarray = branch_A[start_A:end_A]
            # Rotation sequence for Branch A: [Rz, Rx, Rz, Rx]
            rotations_A = [qml.RZ, qml.RX, qml.RZ, qml.RX]
            for feature, op in zip(features_A, rotations_A):
                angle: float = np.pi * feature
                op(phi=angle, wires=[q])

            # Determine the four features for Branch B for qubit q
            start_B: int = 4 * q
            end_B: int = start_B + 4
            features_B: np.ndarray = branch_B[start_B:end_B]
            # Rotation sequence for Branch B: [RX, RZ, RX, RZ]
            rotations_B = [qml.RX, qml.RZ, qml.RX, qml.RZ]
            for feature, op in zip(features_B, rotations_B):
                angle: float = np.pi * feature
                op(phi=angle, wires=[q])

        # Step 2: Apply first global Hadamard layer (H_first) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 3: Apply complete graph entanglement (U_complete) using CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Step 4: Apply middle Hadamard layer (H_mid) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 5: Apply ring entanglement (U_ring): Connect each qubit to its neighbor in a cyclic fashion
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 6: Apply final global Hadamard layer (H_final) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
