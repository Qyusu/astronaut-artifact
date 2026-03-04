import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DistributedFourRoundReuploadingWithHybridEntanglement(BaseFeatureMap):
    """
    Distributed Four-Round Re-uploading with Hybrid Entanglement Feature Map.
    
    This feature map encodes an 80-dimensional input vector onto a 10-qubit circuit using a modulo-indexing scheme.
    Each qubit q is assigned non-contiguous features f_{q + 10*r} (with r = 0,...,7) and rotated in four successive rounds,
    each with a distinct cyclic rotation pattern. Fixed permutation operators (P₁ and P₂) are interleaved between the rounds
    to reshuffle the qubit–feature mappings. Global correlations are first established by a complete graph entanglement layer (U_{ge,1}),
    and then reinforced by a hybrid entanglement layer (U_{hybrid}) which fuses star entanglement (linking a hub qubit with all others)
    with complete entanglement among the remaining qubits. A final complete graph entanglement layer (U_{ge,2}) consolidates the state.
    
    Overall, the state prepared is given by:
        |Φ(x)⟩ = U_{ge,2} · U_{rot,4}(x) · P₂ · U_{rot,3}(x) · U_{hybrid} · U_{rot,2}(x) · P₁ · U_{ge,1} · U_{rot,1}(x) |0⟩^(⊗10),
    where each U_{rot,i}(x) represents a layer of rotations with a distinct cyclic order, and the fixed permutation operators
    P₁ and P₂ are implemented via SWAP gates.

    The input x is expected to be an 80-dimensional NumPy array with values in [0, 1].
    """

    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Distributed Four-Round Re-uploading with Hybrid Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation1 (list, optional): Fixed permutation for the first reordering operator P₁. Must be a permutation
                                           of 0,...,n_qubits-1. Default is [0, 2, 4, 6, 8, 1, 3, 5, 7, 9].
            permutation2 (list, optional): Fixed permutation for the second reordering operator P₂. Must be a permutation
                                           of 0,...,n_qubits-1. Default is [1, 3, 5, 7, 9, 0, 2, 4, 6, 8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set default permutation for P₁ if not provided
        if permutation1 is None:
            self.permutation1 = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]
        else:
            if sorted(permutation1) != list(range(n_qubits)):
                raise ValueError("permutation1 must be a rearrangement of range(n_qubits)")
            self.permutation1 = permutation1
        
        # Set default permutation for P₂ if not provided
        if permutation2 is None:
            self.permutation2 = [1, 3, 5, 7, 9, 0, 2, 4, 6, 8]
        else:
            if sorted(permutation2) != list(range(n_qubits)):
                raise ValueError("permutation2 must be a rearrangement of range(n_qubits)")
            self.permutation2 = permutation2
        
        # Precompute swap gate sequences for the fixed permutation operators
        self.swap_gates_P1 = self._compute_swap_gates(self.permutation1)
        self.swap_gates_P2 = self._compute_swap_gates(self.permutation2)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates required to achieve the target permutation.

        Args:
            target (list): Desired permutation of qubit indices.
        
        Returns:
            List[tuple]: Each tuple (i, j) represents a SWAP operation between wires i and j.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                # Swap the elements in current_order to reflect the SWAP operation
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Distributed Four-Round Re-uploading with Hybrid Entanglement feature map.
        
        The circuit applies the following sequence of operations:
          1. U_{rot,1}(x): First encoding layer with cyclic rotations based on pattern a₁: [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y].
          2. U_{ge,1}: Complete graph entanglement among all qubits using CZ gates.
          3. P₁: Fixed permutation operator (implemented via SWAP gates) using permutation1.
          4. U_{rot,2}(x): Second encoding layer with cyclic pattern a₂: [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
          5. U_{hybrid}: Hybrid entanglement combining star entanglement (hub qubit 0 entangled with all others)
             and complete graph entanglement among qubits 1 to n_qubits-1.
          6. U_{rot,3}(x): Third encoding layer with cyclic pattern a₃: [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
          7. P₂: Fixed permutation operator (via SWAP gates) using permutation2.
          8. U_{rot,4}(x): Fourth encoding layer with cyclic pattern a₄: [R_x, R_RZ, R_y, R_x, R_z, R_y, R_x, R_z] (distinct from earlier patterns).
             (Here, we use a pattern distinct from the previous ones, e.g., [R_x, R_z, R_y, R_x, R_z, R_y, R_x, R_z]).
          9. U_{ge,2}: Final complete graph entanglement among all qubits using CZ gates.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        num_rotations = 8  # Each qubit receives 8 rotations
        
        # Define cyclic rotation patterns for each encoding layer
        pattern1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        pattern2 = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]
        pattern3 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        pattern4 = [qml.RX, qml.RZ, qml.RY, qml.RX, qml.RZ, qml.RY, qml.RX, qml.RZ]
        
        # U_{rot,1}(x): First encoding layer
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern1[r](phi=angle, wires=[q])
        
        # U_{ge,1}: Complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # P₁: Fixed permutation operator via SWAP gates (using permutation1)
        for (i, j) in self.swap_gates_P1:
            qml.SWAP(wires=[i, j])
        
        # U_{rot,2}(x): Second encoding layer
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern2[r](phi=angle, wires=[q])
        
        # U_{hybrid}: Hybrid entanglement
        # Star entanglement: hub qubit 0 entangled with all other qubits
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])
        # Complete entanglement among non-hub qubits (qubits 1 through n_qubits-1)
        for i in range(1, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # U_{rot,3}(x): Third encoding layer
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern3[r](phi=angle, wires=[q])
        
        # P₂: Fixed permutation operator via SWAP gates (using permutation2)
        for (i, j) in self.swap_gates_P2:
            qml.SWAP(wires=[i, j])
        
        # U_{rot,4}(x): Fourth encoding layer
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern4[r](phi=angle, wires=[q])
        
        # U_{ge,2}: Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
