import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ThreeRoundReuploadingWithDualSequentialHybridEntanglementAndFinalPermutation(BaseFeatureMap):
    """
    Three‐Round Re-uploading with Dual Sequential Hybrid Entanglement and Final Permutation Feature Map.

    This feature map encodes an 80-dimensional, PCA-reduced and normalized input onto a 10-qubit system using a modulo-indexing
    scheme. For each qubit q (0-indexed), the assigned features are f[q], f[q+10], f[q+20], …, f[q+70].

    The circuit is constructed as follows (operations are applied in the order listed, i.e., rightmost operation on the ket is applied first):
      1. U_rot,1(x): First encoding round. Each qubit undergoes 8 rotations with cyclic order
         a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y], with rotation angles given by π * f.
      2. U_ge,1: Complete graph entanglement over all qubits (CZ between every pair).
      3. U_rot,2(x): Second encoding round with cyclic order
         a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
      4. P₁: A fixed permutation operator (implemented via SWAP gates) that reorganizes the qubits, e.g., to group them into two clusters.
         Default P₁ is set to [0, 2, 4, 6, 8, 1, 3, 5, 7, 9].
      5. U_bipartite: Bipartite entanglement achieved by applying complete graph entanglement separately within the two clusters:
         cluster 1 = qubits 0–4 and cluster 2 = qubits 5–9.
      6. U_rot,3(x): Third encoding round with cyclic order
         a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
      7. P₂: A second fixed permutation operator to further intermix qubits across clusters.
         Default P₂ is set to [1, 3, 5, 7, 9, 0, 2, 4, 6, 8].
      8. U_ge,final: A final complete graph entanglement over all qubits (CZ between every pair).

    Thus, the overall unitary is given by:
      |Φ(x)⟩ = U_ge,final · P₂ · U_rot,3(x) · U_bipartite · P₁ · U_rot,2(x) · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    All rotation angles are scaled by π and the rotation orders and permutation operators are fixed to ensure a non-trainable, linear
    encoding that is compatible with error mitigation strategies on NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Three‐Round Re-uploading with Dual Sequential Hybrid Entanglement and Final Permutation feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation1 (list, optional): Fixed permutation for operator P₁. Must be a permutation of 0,..., n_qubits-1.
                                           Default is [0, 2, 4, 6, 8, 1, 3, 5, 7, 9].
            permutation2 (list, optional): Fixed permutation for operator P₂. Must be a permutation of 0,..., n_qubits-1.
                                           Default is [1, 3, 5, 7, 9, 0, 2, 4, 6, 8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        if permutation1 is None:
            self.permutation1 = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]
        else:
            if sorted(permutation1) != list(range(n_qubits)):
                raise ValueError("permutation1 must be a rearrangement of range(n_qubits)")
            self.permutation1 = permutation1

        if permutation2 is None:
            self.permutation2 = [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]
        else:
            if sorted(permutation2) != list(range(n_qubits)):
                raise ValueError("permutation2 must be a rearrangement of range(n_qubits)")
            self.permutation2 = permutation2

        # Precompute SWAP gate sequences for permutation operators P₁ and P₂
        self.swap_gates_P1 = self._compute_swap_gates(self.permutation1)
        self.swap_gates_P2 = self._compute_swap_gates(self.permutation2)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates needed to transform the default qubit ordering into the target permutation.

        Args:
            target (list): Desired permutation of qubit indices.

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
        Construct the quantum circuit for the Three‐Round Re-uploading with Dual Sequential Hybrid Entanglement and Final Permutation feature map.

        The circuit is executed in the following sequence:
          1. U_rot,1(x): For each qubit q and rotation index r (r = 0,...,7), apply a rotation from the cyclic order 
             a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with angle = π * x[q + n_qubits * r].
          2. U_ge,1: Apply complete graph entanglement over all qubits (CZ gates between every pair).
          3. U_rot,2(x): For each qubit, apply 8 rotations using cyclic order 
             a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z] with angle = π * x[q + n_qubits * r].
          4. P₁: Apply the fixed permutation operator via a sequence of SWAP gates (using the precomputed swap_gates_P1).
          5. U_bipartite: Apply bipartite entanglement by applying complete graph entanglement separately within two clusters:
             - Cluster 1: qubits 0 to 4
             - Cluster 2: qubits 5 to 9
          6. U_rot,3(x): For each qubit, apply 8 rotations using cyclic order 
             a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x] with angle = π * x[q + n_qubits * r].
          7. P₂: Apply the second fixed permutation operator via SWAP gates (using the precomputed swap_gates_P2).
          8. U_ge,final: Apply a final complete graph entanglement over all qubits (CZ gates between every pair).

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        num_rotations = 8  # Each qubit receives 8 rotation operations
        
        # Define cyclic rotation patterns for each encoding round
        pattern_a1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        pattern_a2 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        pattern_a3 = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]
        
        # Step 1: U_rot,1(x) - First encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a1[r](phi=angle, wires=[q])
        
        # Step 2: U_ge,1 - Complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 3: U_rot,2(x) - Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # Step 4: P₁ - Fixed permutation operator
        for (i, j) in self.swap_gates_P1:
            qml.SWAP(wires=[i, j])
        
        # Step 5: U_bipartite - Bipartite entanglement
        # Cluster 1: qubits 0 to 4
        for i in range(0, self.n_qubits // 2):
            for j in range(i + 1, self.n_qubits // 2):
                qml.CZ(wires=[i, j])
        # Cluster 2: qubits 5 to 9
        for i in range(self.n_qubits // 2, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 6: U_rot,3(x) - Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # Step 7: P₂ - Second fixed permutation operator
        for (i, j) in self.swap_gates_P2:
            qml.SWAP(wires=[i, j])
        
        # Step 8: U_ge,final - Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
