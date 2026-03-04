import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OptimizedOrthogonalReuploadingWithDualPermutationsAndHybridGlobalStarEntanglement(BaseFeatureMap):
    """
    Optimized Orthogonal Re-uploading with Dual Permutations and Hybrid Global-Star Entanglement Feature Map.

    This feature map encodes an 80-dimensional (PCA-reduced and normalized) input vector onto a 10-qubit system via modulo-indexing.
    Specifically, each qubit q (0-indexed) is assigned features f[q], f[q+10], f[q+20], …, f[q+70].

    The circuit is constructed as follows:
      1. U_rot,1(x): First encoding round. Each qubit undergoes 8 rotations following the cyclic order
         a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with rotation angles π·f.
      2. U_ge,1: A complete graph entanglement layer is applied across all qubits (CZ gates between every pair).
      3. P₁: A fixed permutation operator (P₁), determined from classical correlation analysis, is applied
         immediately after U_ge,1 to reshuffle the qubit–feature assignments.
      4. U_rot,2(x): Second encoding round with cyclic order
         a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z] with π-scaled rotations.
      5. Hybrid Entanglement: An interleaved entanglement layer is applied that first performs a star entanglement
         (U_star: CZ between hub qubit 0 and all other qubits) and then applies a complete graph entanglement
         (U_ge,2) among the remaining qubits (qubits 1 to 9).
      6. P₂: A second fixed permutation operator (P₂) is applied to further mix the qubit–feature assignments.
      7. U_rot,3(x): Third encoding round with cyclic order
         a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x] with π-scaled rotations.
      8. U_ge,final: A final complete graph entanglement is applied over all qubits (CZ gates between every pair).

    Overall, the state produced is:
      |Φ(x)⟩ = U_ge,final · U_rot,3(x) · P₂ · (U_star · U_ge,2) · U_rot,2(x) · P₁ · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    All operations are fixed, non-trainable, and linear, with rotation angles computed as π multiplied by the corresponding
    feature value. This structure supports error-mitigation techniques (e.g., Bit Flip Tolerance) on NISQ hardware.
    """

    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Optimized Orthogonal Re-uploading with Dual Permutations and Hybrid Global-Star Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            permutation1 (list, optional): Fixed permutation for operator P₁. Must be a permutation of 0,...,n_qubits-1.
                                           Default is [0, 2, 1, 3, 4, 5, 6, 7, 8, 9] (swaps qubits 1 and 2).
            permutation2 (list, optional): Fixed permutation for operator P₂. Must be a permutation of 0,...,n_qubits-1.
                                           Default is [0, 1, 3, 2, 4, 5, 6, 7, 8, 9] (swaps qubits 2 and 3).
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
        
        # Precompute SWAP gate sequences for both permutation operators
        self.swap_gates_P1 = self._compute_swap_gates(self.permutation1)
        self.swap_gates_P2 = self._compute_swap_gates(self.permutation2)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates needed to transform the default qubit ordering [0, 1, ..., n_qubits-1]
        into the target permutation.

        Args:
            target (list): The desired permutation of qubit indices.

        Returns:
            list: A list of tuples (i, j) representing the SWAP gates to implement the permutation.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                # Swap positions i and j in the current order
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map circuit.

        The circuit is constructed as follows:
          1. U_rot,1(x): For each qubit q and each rotation index r (0 ≤ r < 8), apply a rotation from the cyclic order
             a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with angle = π * x[q + n_qubits * r].
          2. U_ge,1: Apply complete graph entanglement among all qubits via CZ gates for every pair (i, j) with i < j.
          3. P₁: Apply the fixed permutation operator using the precomputed SWAP gates (self.swap_gates_P1).
          4. U_rot,2(x): For each qubit, apply 8 rotations using the cyclic order
             a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z] with the same feature indexing.
          5. U_star: Apply star entanglement by executing CZ gates between the hub qubit (qubit 0) and every other qubit.
          6. U_ge,2: Apply complete graph entanglement among the remaining qubits (qubits 1 to n_qubits-1).
          7. P₂: Apply the second fixed permutation operator using the precomputed SWAP gates (self.swap_gates_P2).
          8. U_rot,3(x): For each qubit, apply 8 rotations using the cyclic order
             a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x] with the same feature indexing.
          9. U_ge,3: Apply a final complete graph entanglement among all qubits via CZ gates for every pair (i, j) with i < j.

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        num_rotations = 8  # Each qubit receives 8 rotations
        
        # Define cyclic rotation patterns for each encoding round
        # a₁: [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y]
        pattern_a1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        # a₂: [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z]
        pattern_a2 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        # a₃: [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x]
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
        
        # Step 3: P₁ - Apply the first fixed permutation operator via SWAP gates
        for (i, j) in self.swap_gates_P1:
            qml.SWAP(wires=[i, j])
        
        # Step 4: U_rot,2(x) - Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # Step 5: U_star - Star entanglement: entangle hub qubit (qubit 0) with all others
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        
        # Step 6: U_ge,2 - Complete graph entanglement among the remaining qubits (qubits 1 to n_qubits-1)
        for i in range(1, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 7: P₂ - Apply the second fixed permutation operator via SWAP gates
        for (i, j) in self.swap_gates_P2:
            qml.SWAP(wires=[i, j])
        
        # Step 8: U_rot,3(x) - Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # Step 9: U_ge,3 - Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
