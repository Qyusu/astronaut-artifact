import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ThreeRoundReuploadingWithEarlyPermutationAndHybridEntanglement(BaseFeatureMap):
    """
    Three-Round Re-uploading with Early Permutation and Hybrid Entanglement Feature Map.

    This feature map prepares an 80-dimensional PCA-reduced and normalized input onto a 10-qubit system.
    The 80 features are distributed over the qubits via a modulo-indexing scheme: for each qubit q, the assigned
    features are f[q], f[q+10], f[q+20], ..., f[q+70].

    The circuit is constructed as follows (applied from right to left):
      1. U_rot,1(x): Each qubit undergoes 8 rotations with a fixed cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y],
         where each rotation angle is π multiplied by the corresponding feature value.
      2. U_ge,1: A complete graph entanglement layer is applied by executing CZ gates between every pair of qubits.
      3. P: A fixed permutation operator is applied (implemented via a series of SWAP gates) to gently reshuffle the qubit–feature
         assignments.
      4. U_rot,2(x): A second encoding round using a cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
      5. U_ge,hybrid: A hybrid entanglement layer that first applies a star entanglement (entangling the hub qubit with all others)
         and then a complete graph entanglement among the remaining qubits.
      6. U_rot,3(x): A third encoding round using a cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
      7. U_ge,final: A final complete graph entanglement layer is applied over all qubits.

    Overall, the state is prepared as:
      |Φ(x)⟩ = U_ge,final · U_rot,3(x) · U_ge,hybrid · U_rot,2(x) · P · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).

    All rotation angles are π-scaled and the rotation orders and permutation operator are fixed,
    ensuring a non-trainable, linear encoding that promotes robust feature mixing.
    """

    def __init__(self, n_qubits: int = 10, permutation: list = None) -> None:
        """
        Initialize the Three-Round Re-uploading with Early Permutation and Hybrid Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation (list, optional): A fixed permutation operator for minimal reshuffling of qubit assignments.
                                          It must be a permutation of 0,...,n_qubits-1. 
                                          Default is set to [0, 2, 1, 3, 4, 5, 6, 7, 8, 9], which swaps qubits 1 and 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Set default permutation operator if not provided
        if permutation is None:
            self.permutation = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9]
        else:
            if sorted(permutation) != list(range(n_qubits)):
                raise ValueError("permutation must be a rearrangement of range(n_qubits)")
            self.permutation = permutation

        # Precompute the SWAP gate sequence for the permutation operator P
        self.swap_gates = self._compute_swap_gates(self.permutation)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates needed to transform the default qubit order into the target permutation.

        Args:
            target (list): Desired permutation of qubit indices.

        Returns:
            list: A list of tuples (i, j), where each tuple represents a SWAP gate between qubits i and j.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                # Perform the swap in the current order to update the mapping
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Three-Round Re-uploading with Early Permutation and Hybrid Entanglement feature map.

        The operations are applied in the following sequence:
          1. U_rot,1(x): Apply 8 rotations per qubit using cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y].
             For each qubit q and rotation index r, the rotation angle is π * x[q + n_qubits * r].
          2. U_ge,1: Apply complete graph entanglement over all qubits (CZ gates between every pair).
          3. P: Apply the fixed permutation operator using a series of SWAP gates.
          4. U_rot,2(x): Apply a second round of 8 rotations using cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
          5. U_ge,hybrid: Apply a hybrid entanglement layer consisting of:
                - A star entanglement: CZ gates between the hub qubit (qubit 0) and all other qubits.
                - A complete entanglement among the remaining qubits (qubits 1 to n_qubits-1).
          6. U_rot,3(x): Apply a third round of 8 rotations using cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
          7. U_ge,final: Apply a final complete graph entanglement over all qubits.

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        num_rotations = 8  # Each qubit receives 8 rotation operations
        
        # Define cyclic rotation patterns for each encoding layer
        pattern_a1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        pattern_a2 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        pattern_a3 = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]
        
        # U_rot,1(x): First encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a1[r](phi=angle, wires=[q])
        
        # U_ge,1: Complete graph entanglement (CZ gates between every pair of qubits)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # P: Fixed permutation operator via precomputed SWAP gates
        for (i, j) in self.swap_gates:
            qml.SWAP(wires=[i, j])
        
        # U_rot,2(x): Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # U_ge,hybrid: Hybrid entanglement layer
        # First, star entanglement: entangle hub qubit (qubit 0) with all other qubits
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        # Then, complete entanglement among the remaining qubits (qubits 1 to n_qubits-1)
        for i in range(1, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # U_rot,3(x): Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # U_ge,final: Final complete graph entanglement over all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
