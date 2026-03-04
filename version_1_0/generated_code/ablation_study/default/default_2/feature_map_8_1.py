import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ThreeRoundReuploadingWithSingleMidCircuitPermutationAndGlobalCompleteGraphEntanglement(BaseFeatureMap):
    """
    Three‐Round Re-uploading with Single Mid-Circuit Permutation and Global Complete Graph Entanglement Feature Map.

    This feature map takes an 80-dimensional PCA-reduced and normalized input and maps it onto a 10-qubit system.
    The mapping uses modulo-indexing so that each qubit q is assigned features:
      f[q], f[q+10], f[q+20], ..., f[q+70].

    The circuit is constructed in three encoding rounds:
      1. U_rot,1(x): Each qubit undergoes 8 rotations following the cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y],
         with each rotation angle given by π multiplied by the corresponding feature value.
      2. U_ge,1: A complete graph entanglement layer is applied by executing CZ gates between every pair of qubits.
      3. P: A fixed permutation operator (implemented via SWAP gates) is applied immediately after U_ge,1 to reshuffle the
         qubit–feature assignments.
      4. U_rot,2(x): The second encoding round uses a different cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
      5. U_rot,3(x): The third encoding round applies 8 rotations per qubit with cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
      6. U_ge,3: A final complete graph entanglement layer is applied over all qubits using CZ gates between every pair.

    Overall, the state prepared is:
      |Φ(x)⟩ = U_ge,3 · U_rot,3(x) · U_rot,2(x) · P · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    All operations are fixed and linear (non-trainable), with rotation angles scaled by π, ensuring a robust Fourier
    representation of the input that is suitable for QSVM classification on NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, permutation: list = None) -> None:
        """
        Initialize the Three‐Round Re-uploading with Single Mid-Circuit Permutation and Global Complete Graph Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits to use, default is 10.
            permutation (list, optional): Fixed permutation operator for reshuffling qubit–feature assignments.
                                          It must be a permutation of 0,..., n_qubits-1.
                                          Default is [0, 1, 3, 2, 4, 5, 6, 7, 8, 9] (swapping qubits 2 and 3 in 0-indexing).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        # Set default permutation operator if not provided
        if permutation is None:
            self.permutation = [0, 1, 3, 2, 4, 5, 6, 7, 8, 9]
        else:
            if sorted(permutation) != list(range(n_qubits)):
                raise ValueError("permutation must be a rearrangement of range(n_qubits)")
            self.permutation = permutation
        
        # Precompute the SWAP gate sequence for the fixed permutation operator P
        self.swap_gates = self._compute_swap_gates(self.permutation)
        
    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates required to convert the default qubit ordering
        [0, 1, 2, ..., n_qubits-1] into the target permutation.
        
        Args:
            target (list): The desired permutation of qubit indices.
        Returns:
            list: A list of tuples (i, j) representing the SWAP operations to implement the permutation.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                # Swap the positions in the current order to reflect the SWAP operation
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit applies the following operations in sequence:
          1. U_rot,1(x): For each qubit q (0 ≤ q < n_qubits) and rotation index r (0 ≤ r < 8),
             apply a rotation gate from the cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with
             angle = π * x[q + n_qubits * r].
          2. U_ge,1: Apply a complete graph entanglement layer by applying CZ gates between every pair of qubits.
          3. P: Apply a fixed permutation operator via a sequence of SWAP gates (using the precomputed swap_gates).
          4. U_rot,2(x): For each qubit, apply 8 rotations using the cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
          5. U_rot,3(x): For each qubit, apply 8 rotations using the cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
          6. U_ge,3: Apply a final complete graph entanglement layer over all qubits by applying CZ gates between every pair.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        num_rotations = 8  # Each qubit receives 8 rotation operations
        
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
        
        # Step 3: P - Fixed permutation operator
        for (i, j) in self.swap_gates:
            qml.SWAP(wires=[i, j])
        
        # Step 4: U_rot,2(x) - Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # Step 5: U_rot,3(x) - Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # Step 6: U_ge,3 - Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
