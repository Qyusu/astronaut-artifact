import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ThreeRoundReuploadingWithDelayedDualPermutationsAndInterleavedGlobalBipartiteEntanglement(BaseFeatureMap):
    """
    Three‐Round Re-uploading with Delayed Dual Permutations and Interleaved Global-Bipartite Entanglement Feature Map.

    This feature map encodes an 80-dimensional (PCA-reduced and normalized) input vector onto a 10-qubit system using a modulo-indexing scheme.
    Each qubit q (0-indexed) is assigned features as follows:
        f[q], f[q+10], f[q+20], …, f[q+70]
    ensuring a diverse and distributed representation of the input.

    The circuit is constructed in the following sequential steps:
      1. U_rot,1(x): First encoding round. For each qubit, 8 rotations are applied in the fixed cyclic order
         a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with rotation angles computed as π times the corresponding feature value.
      2. U_ge,1: A complete graph entanglement layer is applied across all qubits by executing CZ gates between every pair.
      3. P₁: A fixed permutation operator (P₁) is applied to reshuffle the qubit–feature assignments; the default permutation
         is set to [0, 2, 1, 3, 4, 5, 6, 7, 8, 9].
      4. U_rot,2(x): Second encoding round. Each qubit undergoes 8 rotations with cyclic order
         a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z] using the same modulo-indexing of features.
      5. U_ge,bipartite: An interleaved bipartite entanglement layer is applied by executing complete graph entanglement
         within two clusters (qubits 0–4 and qubits 5–9), capturing robust local correlations.
      6. P₂: A second fixed permutation operator (P₂) is applied to further intermix the qubit–feature assignments; the default
         is set to [0, 1, 3, 2, 4, 5, 6, 7, 8, 9].
      7. U_rot,3(x): Third encoding round. Each qubit undergoes 8 rotations with cyclic order
         a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x] using the same feature indexing.
      8. U_ge,final: A final complete graph entanglement layer is applied over all qubits via CZ gates between every pair.

    Overall, the unitary implemented is given by:
      |Φ(x)⟩ = U_ge,final · U_rot,3(x) · P₂ · U_ge,bipartite · U_rot,2(x) · P₁ · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    All operations are fixed, non-trainable and linear, with rotation angles scaled by π. This design supports error
    mitigation strategies (e.g. Bit Flip Tolerance) to enhance kernel reliability on noisy quantum hardware.
    """

    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Three‐Round Re-uploading with Delayed Dual Permutations and Interleaved Global-Bipartite Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation1 (list, optional): Fixed permutation operator P₁, a permutation of 0,...,n_qubits-1.
                                           Default is [0, 2, 1, 3, 4, 5, 6, 7, 8, 9].
            permutation2 (list, optional): Fixed permutation operator P₂, a permutation of 0,...,n_qubits-1.
                                           Default is [0, 1, 3, 2, 4, 5, 6, 7, 8, 9].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        if permutation1 is None:
            self.permutation1 = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9]
        else:
            if sorted(permutation1) != list(range(n_qubits)):
                raise ValueError("permutation1 must be a rearrangement of range(n_qubits)")
            self.permutation1 = permutation1

        if permutation2 is None:
            self.permutation2 = [0, 1, 3, 2, 4, 5, 6, 7, 8, 9]
        else:
            if sorted(permutation2) != list(range(n_qubits)):
                raise ValueError("permutation2 must be a rearrangement of range(n_qubits)")
            self.permutation2 = permutation2

        # Precompute the SWAP gate sequences for the permutation operators P₁ and P₂
        self.swap_gates_P1 = self._compute_swap_gates(self.permutation1)
        self.swap_gates_P2 = self._compute_swap_gates(self.permutation2)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gate operations required to transform the default qubit order [0, 1, ..., n_qubits-1]
        into the target permutation.

        Args:
            target (list): The desired permutation of qubit indices.

        Returns:
            list: A list of tuples (i, j) representing the SWAP operations.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit applies the following operations sequentially:
          1. U_rot,1(x): For each qubit q (0 ≤ q < n_qubits) and for each rotation index r (0 ≤ r < 8),
             apply a rotation from the cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with angle
             = π * x[q + n_qubits * r].
          2. U_ge,1: Apply complete graph entanglement among all qubits by applying CZ gates between every
             pair of qubits (i, j) with i < j.
          3. P₁: Apply the fixed permutation operator via the precomputed SWAP gates (self.swap_gates_P1).
          4. U_rot,2(x): For each qubit, apply 8 rotations using the cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
             with the same modulo-indexed feature assignment.
          5. U_ge,bipartite: Apply interleaved bipartite entanglement by performing complete graph entanglement within
             two clusters: cluster 1 (qubits 0–4) and cluster 2 (qubits 5–9).
          6. P₂: Apply the second fixed permutation operator via the precomputed SWAP gates (self.swap_gates_P2).
          7. U_rot,3(x): For each qubit, apply 8 rotations using the cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
             with the same feature indexing.
          8. U_ge,final: Apply a final complete graph entanglement across all qubits by applying CZ gates between every pair.

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        num_rotations = 8  # Each qubit receives 8 rotations
        
        # Define cyclic rotation patterns for each encoding round:
        # a₁: [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y]
        pattern_a1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        # a₂: [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
        pattern_a2 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        # a₃: [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
        pattern_a3 = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]
        
        # Step 1: U_rot,1(x) - First encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                index = q + self.n_qubits * r
                angle = np.pi * x[index]
                pattern_a1[r](phi=angle, wires=[q])
        
        # Step 2: U_ge,1 - Complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 3: P₁ - Fixed permutation operator via SWAP gates
        for (i, j) in self.swap_gates_P1:
            qml.SWAP(wires=[i, j])
        
        # Step 4: U_rot,2(x) - Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                index = q + self.n_qubits * r
                angle = np.pi * x[index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # Step 5: U_ge,bipartite - Interleaved bipartite entanglement
        # Cluster 1: qubits 0 to 4
        for i in range(0, self.n_qubits // 2):
            for j in range(i + 1, self.n_qubits // 2):
                qml.CZ(wires=[i, j])
        # Cluster 2: qubits 5 to 9
        for i in range(self.n_qubits // 2, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 6: P₂ - Second fixed permutation operator via SWAP gates
        for (i, j) in self.swap_gates_P2:
            qml.SWAP(wires=[i, j])
        
        # Step 7: U_rot,3(x) - Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                index = q + self.n_qubits * r
                angle = np.pi * x[index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # Step 8: U_ge,final - Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
