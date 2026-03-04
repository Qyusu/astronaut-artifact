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
    scheme. For each qubit q, the assigned features are f[q], f[q+10], f[q+20], …, f[q+70].

    The circuit is constructed as follows (gates are applied in the order below):
      1. U_rot,1(x): First encoding round. Each qubit undergoes 8 rotations with a fixed cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y],
         with rotation angles given by π times the corresponding feature value.
      2. U_ge,1: A complete graph entanglement is applied over all qubits (CZ gates between every pair).
      3. P₁: A fixed permutation operator (implemented via SWAP gates) is applied to gently reshuffle the qubit–feature assignments.
      4. U_rot,2(x): Second encoding round using a cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
      5. U_hybrid: A dual sequential hybrid entanglement layer is applied, consisting of a star entanglement (entangling the hub qubit with all others) followed
         by complete entanglement among the remaining qubits (i.e. a complete graph on qubits 1 through 9).
      6. U_rot,3(x): Third encoding round using a cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
      7. P₂: A second fixed permutation operator is applied via SWAP gates to further mix the feature mapping.
      8. U_ge,final: A final complete graph entanglement over all qubits consolidates correlations.

    Overall, the unitary implemented is:
      |Φ(x)⟩ = U_ge,final · P₂ · U_rot,3(x) · U_hybrid · U_rot,2(x) · P₁ · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    All rotation angles are set as π times the corresponding normalized feature, and the rotation orders and permutation operators
    are fixed (non-trainable), ensuring a linear encoding amenable to error mitigation techniques on NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Three‐Round Re-uploading with Dual Sequential Hybrid Entanglement and Final Permutation feature map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            permutation1 (list, optional): Fixed permutation for operator P₁. Must be a permutation of 0,..., n_qubits-1.
                                           Default is [0, 2, 1, 3, 4, 5, 6, 7, 8, 9] (swaps qubits 1 and 2 in 0-indexing).
            permutation2 (list, optional): Fixed permutation for operator P₂. Must be a permutation of 0,..., n_qubits-1.
                                           Default is [0, 1, 3, 2, 4, 5, 6, 7, 8, 9] (swaps qubits 2 and 3 in 0-indexing).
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

        # Precompute SWAP sequences for the permutation operators P₁ and P₂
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

        The operations are executed in the following sequence:
          1. U_rot,1(x): For each qubit q and rotation index r (r = 0,...,7), apply a rotation from the cyclic order
             a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with angle = π * x[q + n_qubits * r].
          2. U_ge,1: Apply complete graph entanglement over all qubits (CZ between every pair).
          3. P₁: Apply the fixed permutation operator via SWAP gates as precomputed (P₁).
          4. U_rot,2(x): For each qubit, apply 8 rotations using cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
          5. U_hybrid: Apply dual sequential hybrid entanglement, consisting of:
                 - Star entanglement: for q = 1 to n_qubits-1, apply CZ between qubit 0 and q.
                 - Complete graph entanglement among qubits 1 to n_qubits-1.
          6. U_rot,3(x): For each qubit, apply 8 rotations using cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
          7. P₂: Apply the second fixed permutation operator via SWAP gates as precomputed (P₂).
          8. U_ge,final: Apply a final complete graph entanglement over all qubits (CZ between every pair).

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        num_rotations = 8  # Each qubit receives 8 rotations
        
        # Define cyclic rotation patterns for the three encoding rounds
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
        
        # Step 3: P₁ - Fixed permutation operator
        for (i, j) in self.swap_gates_P1:
            qml.SWAP(wires=[i, j])
        
        # Step 4: U_rot,2(x) - Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # Step 5: U_hybrid - Dual sequential hybrid entanglement
        # 5a: Star entanglement (hub qubit 0 with all others)
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        # 5b: Complete graph entanglement among qubits 1 to n_qubits-1
        for i in range(1, self.n_qubits):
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
