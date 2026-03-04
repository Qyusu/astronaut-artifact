import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ThreeRoundReuploadingWithDelayedPermutationAndUnifiedGlobalCompleteGraphEntanglement(BaseFeatureMap):
    """
    Three‐Round Re-uploading with Delayed Dual Permutations and Global-Star Interleaved Entanglement Feature Map.

    This feature map encodes an 80-dimensional, PCA-reduced and normalized input onto a 10-qubit system using a modulo-indexing
    scheme. For each qubit q (0-indexed), the assigned features are:
        f[q], f[q+10], f[q+20], ..., f[q+70]
    ensuring a dispersed representation of the input.

    The circuit is constructed as follows:
      1. U_rot,1(x): The first encoding round applies 8 rotations per qubit following the cyclic order
         a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with angles π·f.
      2. U_ge,1: A complete graph entanglement is applied over all qubits (i.e. CZ between every pair).
      3. P₁: A fixed permutation operator is applied immediately after U_ge,1 to reshuffle the qubit–feature assignments.
      4. U_rot,2(x): The second encoding round uses a different cyclic order
         a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z] with π-scaled rotations.
      5. U_star: A star entanglement layer is applied by entangling a hub qubit (qubit 0) with all others.
      6. U_ge,2: A complete graph entanglement is applied among the remaining qubits (qubits 1 to 9) to reinforce global correlations.
      7. U_rot,3(x): The third encoding round applies 8 rotations per qubit using the cyclic order
         a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x] with π·f.
      8. U_ge,final: A final complete graph entanglement is applied over all qubits (i.e. CZ between every pair).

    Overall, the state prepared is given by:
      |Φ(x)⟩ = U_ge,final · U_rot,3(x) · U_ge,2 · U_star · U_rot,2(x) · P₁ · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    Note: All rotation angles are computed as π multiplied by the corresponding feature (distributed via modulo-indexing),
          and all operations (rotations, entanglement, and permutation) are fixed, non-trainable, linear operations.
    """

    def __init__(self, n_qubits: int = 10, permutation: list = None) -> None:
        """
        Initialize the Three‐Round Re-uploading with Delayed Dual Permutations and Unified Global Complete Graph Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            permutation (list, optional): Fixed permutation operator for reshuffling qubit–feature assignments.
                                          It must be a permutation of 0,..., n_qubits-1.
                                          Default is set to [0, 2, 1, 3, 4, 5, 6, 7, 8, 9] (i.e. swapping qubits 1 and 2 in 0-indexing).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        if permutation is None:
            self.permutation = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9]
        else:
            if sorted(permutation) != list(range(n_qubits)):
                raise ValueError("permutation must be a rearrangement of range(n_qubits)")
            self.permutation = permutation

        # Precompute the SWAP gate sequence to implement the fixed permutation operator P₁
        self.swap_gates = self._compute_swap_gates(self.permutation)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates needed to transform the default qubit ordering [0, 1, ..., n_qubits-1]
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

        The operations are applied in the following order:
          1. U_rot,1(x): For each qubit q and each rotation index r (r = 0,...,7),
             apply a rotation from the cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] with angle = π * x[q + n_qubits * r].
          2. U_ge,1: Apply complete graph entanglement among all qubits (apply CZ gates for every pair i < j).
          3. P₁: Apply the fixed permutation operator via the precomputed SWAP gates.
          4. U_rot,2(x): For each qubit, apply 8 rotations using the cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z] with the same feature indexing.
          5. U_star: Apply star entanglement by entangling the hub qubit (qubit 0) with all other qubits.
          6. U_ge,2: Apply complete graph entanglement among the remaining qubits (qubits 1 to n_qubits-1).
          7. U_rot,3(x): For each qubit, apply 8 rotations using the cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x] with the same feature indexing.
          8. U_ge,final: Apply a final complete graph entanglement over all qubits (CZ gates for every pair).

        Args:
            x (np.ndarray): An 80-dimensional input vector with values normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        num_rotations = 8  # Each qubit will receive 8 rotation operations
        
        # Define cyclic rotation patterns for each round:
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
        
        # Step 3: P₁ - Fixed permutation operator via SWAP gates
        for (i, j) in self.swap_gates:
            qml.SWAP(wires=[i, j])
        
        # Step 4: U_rot,2(x) - Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # Step 5: U_star - Star entanglement: entangle hub qubit (qubit 0) with all other qubits
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        
        # Step 6: U_ge,2 - Complete graph entanglement among the remaining qubits (qubits 1 to n_qubits-1)
        for i in range(1, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Step 7: U_rot,3(x) - Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # Step 8: U_ge,final - Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
