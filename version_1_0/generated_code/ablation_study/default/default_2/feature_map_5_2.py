import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DistributedThreeRoundReuploadingWithGlobalStarEntanglement(BaseFeatureMap):
    """
    Distributed Three-Round Re-uploading with Global Star Entanglement Feature Map.

    This feature map encodes an 80-dimensional input (after PCA reduction and normalization) into a 10-qubit system.
    The 80 features are distributed among the qubits via a predetermined permutation that assigns each qubit non-adjacent
    segments of the input (i.e., qubit q receives features f[q], f[q+10], f[q+20], ..., f[q+70]).

    The encoding is performed in three rounds:
      1. U_rot,1(x): Each qubit undergoes 8 rotations using a fixed cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y].
         The rotation angles are π multiplied by the corresponding feature values.
      2. U_star,1: A star entanglement layer is applied by entangling a hub qubit (qubit 0) with all other qubits via CZ gates.
      3. P₁: A fixed permutation operator is then applied to reshuffle the qubit–feature assignments.
      4. U_rot,2(x): The second encoding round uses a different cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
      5. U_star,2: Another star entanglement layer (hub entangling with all others) is applied.
      6. P₂: A second fixed permutation operator reassigns the qubits.
      7. U_rot,3(x): The final encoding round uses a third cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
      8. U_star,3: A final star entanglement layer completes the circuit.

    Overall, the state prepared is:
      |Φ(x)⟩ = U_star,3 · U_rot,3(x) · P₂ · U_star,2 · U_rot,2(x) · P₁ · U_star,1 · U_rot,1(x) |0⟩^(⊗10).

    All rotation angles are set as π times the associated feature value, and the permutation operators
    as well as the rotation orders are fixed (non-trainable), ensuring robust feature mixing and generalization.
    """

    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Distributed Three-Round Re-uploading with Global Star Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            permutation1 (list, optional): Fixed permutation for the first permutation operator P₁. Must be a permutation of 0,...,n_qubits-1.
                                           Default is the reverse order of qubits.
            permutation2 (list, optional): Fixed permutation for the second permutation operator P₂. Must be a permutation of 0,...,n_qubits-1.
                                           Default is a cyclic shift with the last qubit first.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        # Default permutation for P₁: reverse order
        if permutation1 is None:
            self.permutation1 = list(range(n_qubits))[::-1]
        else:
            if sorted(permutation1) != list(range(n_qubits)):
                raise ValueError("permutation1 must be a rearrangement of range(n_qubits)")
            self.permutation1 = permutation1
        
        # Default permutation for P₂: cyclic shift with last qubit first
        if permutation2 is None:
            self.permutation2 = [n_qubits - 1] + list(range(n_qubits - 1))
        else:
            if sorted(permutation2) != list(range(n_qubits)):
                raise ValueError("permutation2 must be a rearrangement of range(n_qubits)")
            self.permutation2 = permutation2
        
        # Precompute swap gate sequences for fixed permutation operators P₁ and P₂
        self.swap_gates_P1 = self._compute_swap_gates(self.permutation1)
        self.swap_gates_P2 = self._compute_swap_gates(self.permutation2)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates needed to transform the default qubit order into the target permutation.

        Args:
            target (list): Desired permutation of qubit indices.

        Returns:
            list: A list of tuples (i, j), where each tuple represents a SWAP operation between qubits i and j.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                # Swap the positions in current_order
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Distributed Three-Round Re-uploading with Global Star Entanglement feature map.

        The circuit is executed in the following sequence:
          1. U_rot,1(x): For each qubit, apply 8 rotations using the cyclic order a₁ = [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y] and
             angles π * f, where f is assigned via a modulo-indexing scheme (feature index = q + 10*r).
          2. U_star,1: Apply a star entanglement layer by entangling the hub qubit (qubit 0) with all other qubits using CZ gates.
          3. P₁: Apply the fixed permutation operator P₁ using precomputed SWAP gates.
          4. U_rot,2(x): For each qubit, apply 8 rotations using the cyclic order a₂ = [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
          5. U_star,2: Apply a second star entanglement layer (hub qubit with all others).
          6. P₂: Apply the fixed permutation operator P₂ using precomputed SWAP gates.
          7. U_rot,3(x): For each qubit, apply 8 rotations using the cyclic order a₃ = [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
          8. U_star,3: Apply a final star entanglement layer (hub qubit with all others).

        Args:
            x (np.ndarray): An 80-dimensional input vector with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        num_rotations = 8  # Each qubit receives 8 rotation operations
        
        # Define cyclic rotation order lists for each encoding layer
        pattern_a1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        pattern_a2 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        pattern_a3 = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]
        
        # U_rot,1(x): First encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a1[r](phi=angle, wires=[q])
        
        # U_star,1: First star entanglement layer (hub qubit 0 with all others)
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        
        # P₁: Fixed permutation operator
        for (i, j) in self.swap_gates_P1:
            qml.SWAP(wires=[i, j])
        
        # U_rot,2(x): Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a2[r](phi=angle, wires=[q])
        
        # U_star,2: Second star entanglement layer (hub qubit 0 with all others)
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        
        # P₂: Second fixed permutation operator
        for (i, j) in self.swap_gates_P2:
            qml.SWAP(wires=[i, j])
        
        # U_rot,3(x): Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern_a3[r](phi=angle, wires=[q])
        
        # U_star,3: Final star entanglement layer (hub qubit 0 with all others)
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
