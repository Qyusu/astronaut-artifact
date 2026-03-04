import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ThreeRoundReuploadingWithDelayedPermutationAndDualHybridEntanglement(BaseFeatureMap):
    """
    Three-Round Re-uploading with Delayed Permutation and Dual Hybrid Entanglement Feature Map.

    This feature map encodes an 80-dimensional, PCA-reduced and normalized input onto a 10-qubit system.
    The 80 features are distributed among the qubits using modulo-indexing, so that each qubit q
    is assigned features f[q], f[q+10], f[q+20], ..., f[q+70].

    The circuit applies the following operations in sequence (operators are applied in the order
    they are called, with the rightmost operation on the ket applied first):
      1. U_rot,1(x): First encoding round. Each qubit undergoes 8 rotations using the cyclic
         order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with rotation angles π * f.
      2. U_ge,1: Complete graph entanglement among all qubits (CZ gates between every pair).
      3. U_rot,2(x): Second encoding round using a different cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
      4. P: A fixed permutation operator is applied after the second encoding round to delay state reshuffling.
      5. U_hybrid: Dual hybrid entanglement layer, consisting of a star entanglement (hub qubit entangled with all others)
         followed by complete graph entanglement among the remaining qubits.
      6. U_rot,3(x): Third encoding round using cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
      7. U_ge,final: Final complete graph entanglement among all qubits.

    Overall, the prepared state is given by:
      |Φ(x)⟩ = U_ge,final · U_rot,3(x) · U_hybrid · U_rot,2(x) · P · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    All rotation angles are set as π times the corresponding feature value and all parameters
    (rotation orders and permutation) are fixed, ensuring a non-trainable, linear encoding ideal for QSVM kernels.
    """

    def __init__(self, n_qubits: int = 10, permutation: list = None) -> None:
        """
        Initialize the Three-Round Re-uploading with Delayed Permutation and Dual Hybrid Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation (list, optional): Fixed permutation operator for minimal reshuffling of qubit assignments.
                                          Must be a permutation of 0,...,n_qubits-1.
                                          Default is [0, 1, 3, 2, 4, 5, 6, 7, 8, 9] (swapping qubits 2 and 3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        if permutation is None:
            self.permutation = [0, 1, 3, 2, 4, 5, 6, 7, 8, 9]
        else:
            if sorted(permutation) != list(range(n_qubits)):
                raise ValueError("permutation must be a rearrangement of range(n_qubits)")
            self.permutation = permutation
        
        # Precompute the sequence of SWAP gates required to implement the permutation operator P
        self.swap_gates = self._compute_swap_gates(self.permutation)
        
    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates needed to transform the default qubit ordering into the target permutation.

        Args:
            target (list): The desired permutation of qubit indices.
        Returns:
            list: A list of tuples (i, j) representing the SWAP gate operations.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                # Update the current ordering to reflect the SWAP
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Three-Round Re-uploading with Delayed Permutation and Dual Hybrid Entanglement feature map.

        The circuit is constructed in the following sequence:
          1. U_rot,1(x): For each qubit q and rotation index r, apply a rotation gate from the cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y]
             with angle = π * x[q + n_qubits * r].
          2. U_ge,1: Apply CZ gates between every pair of qubits (complete graph entanglement).
          3. U_rot,2(x): For each qubit, apply 8 rotations using cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
          4. P: Apply the fixed permutation operator via a sequence of SWAP gates (delaying permutation until after U_rot,2).
          5. U_hybrid: Apply a dual hybrid entanglement layer that first performs star entanglement (entangling the hub qubit with all others)
             and then a complete graph entanglement among the remaining qubits.
          6. U_rot,3(x): For each qubit, apply 8 rotations using cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
          7. U_ge,final: Apply a final complete graph entanglement (CZ gates between every pair of qubits).

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        num_rotations = 8  # Each qubit will receive 8 rotation operations
        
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
        
        # Step 3: U_rot,2(x) - Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # Step 4: P - Apply the fixed permutation operator via SWAP gates
        for (i, j) in self.swap_gates:
            qml.SWAP(wires=[i, j])
        
        # Step 5: U_hybrid - Dual hybrid entanglement layer
        # Star entanglement: entangle the hub qubit (qubit 0) with all other qubits
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        # Complete graph entanglement among the remaining qubits (qubits 1 to n_qubits-1)
        for i in range(1, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 6: U_rot,3(x) - Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # Step 7: U_ge,final - Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
