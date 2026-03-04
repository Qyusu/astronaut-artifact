import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DistributedThreeRoundReuploadingWithGlobalCompleteGraphEntanglement(BaseFeatureMap):
    """
    Distributed Three-Round Re-uploading with Global Complete Graph Entanglement Feature Map.
    
    This feature map prepares an 80-dimensional input state (after PCA reduction and normalization) on a 10-qubit
    system. The 80 features are distributed among the qubits via a modulo-indexing scheme: qubit q encodes
    features f[q], f[q+10], f[q+20], ..., f[q+70].
    
    Three encoding layers are applied as follows:
      • U_rot,1(x): Each qubit undergoes 8 rotations with a cyclic order given by
          [R_x, R_y, R_z, R_x, R_y, R_z, R_x, R_y].
      • U_rot,2(x): A second round of rotations is applied with cyclic order
          [R_y, R_z, R_x, R_y, R_z, R_x, R_y, R_z].
      • U_rot,3(x): A third round of rotations is applied with cyclic order
          [R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x].
    In between these encoding layers, complete graph entanglement layers (U_ge,i) are applied by running CZ gates
    between every pair of qubits, and fixed permutation operators (P1 and P2) are performed to reshuffle the
    qubit–feature assignments.
    
    The overall mapping is given by:
      |Φ(x)⟩ = U_ge,3 · U_rot,3(x) · P2 · U_ge,2 · U_rot,2(x) · P1 · U_ge,1 · U_rot,1(x) |0⟩^(⊗10).
    
    All rotation angles are set to π times the corresponding normalized feature value.
    """
    
    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Distributed Three-Round Re-uploading with Global Complete Graph Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation1 (list, optional): Fixed permutation for operator P1. Must be a permutation of 0,..,n_qubits-1.
                                           Default is the reverse order.
            permutation2 (list, optional): Fixed permutation for operator P2. Must be a permutation of 0,..,n_qubits-1.
                                           Default is a cyclic shift: last qubit followed by the others in order.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        # Set default permutation for P1: reverse order
        if permutation1 is None:
            self.permutation1 = list(range(n_qubits))[::-1]
        else:
            if sorted(permutation1) != list(range(n_qubits)):
                raise ValueError("permutation1 must be a rearrangement of range(n_qubits)")
            self.permutation1 = permutation1
        
        # Set default permutation for P2: cyclic shift with the last qubit first
        if permutation2 is None:
            self.permutation2 = [n_qubits - 1] + list(range(n_qubits - 1))
        else:
            if sorted(permutation2) != list(range(n_qubits)):
                raise ValueError("permutation2 must be a rearrangement of range(n_qubits)")
            self.permutation2 = permutation2
        
        # Precompute the SWAP gate sequences for the fixed permutation operators
        self.swap_gates_P1 = self._compute_swap_gates(self.permutation1)
        self.swap_gates_P2 = self._compute_swap_gates(self.permutation2)
        
    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates needed to transform the default qubit order
        into the target permutation.

        Args:
            target (list): The desired permutation of qubit indices.

        Returns:
            list: A list of tuples (i, j) where each tuple represents a SWAP gate between qubits i and j.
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
        Build the quantum circuit for the feature map.

        The operations are performed in the following sequence:
          1. U_rot,1(x): For each qubit q, apply 8 rotations (with axes given by pattern1) using angles π*x[q+10*r].
          2. U_ge,1: Apply complete graph entanglement (CZ between every pair of qubits).
          3. P1: Apply a fixed permutation operator (implemented via SWAP gates) to reshuffle qubit assignments.
          4. U_rot,2(x): Second encoding layer with a different rotation pattern (pattern2).
          5. U_ge,2: Apply another complete graph entanglement layer.
          6. P2: Apply a second fixed permutation operator (via SWAP gates).
          7. U_rot,3(x): Third encoding layer with a third cyclic rotation pattern (pattern3).
          8. U_ge,3: Apply a final complete graph entanglement layer over all qubits.

        Args:
            x (np.ndarray): Input vector of shape (80,), with each element normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        num_rotations = 8  # Each qubit will receive 8 rotations
        
        # Define the cyclic rotation patterns for each encoding layer
        pattern1 = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        pattern2 = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        pattern3 = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]
        
        # U_rot,1(x): First encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern1[r](phi=angle, wires=[q])
        
        # U_ge,1: Complete graph entanglement layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # P1: Fixed permutation operator
        for (i, j) in self.swap_gates_P1:
            qml.SWAP(wires=[i, j])
        
        # U_rot,2(x): Second encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern2[r](phi=angle, wires=[q])
        
        # U_ge,2: Second complete graph entanglement layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # P2: Second fixed permutation operator
        for (i, j) in self.swap_gates_P2:
            qml.SWAP(wires=[i, j])
        
        # U_rot,3(x): Third encoding round
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                pattern3[r](phi=angle, wires=[q])
        
        # U_ge,3: Final complete graph entanglement layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
