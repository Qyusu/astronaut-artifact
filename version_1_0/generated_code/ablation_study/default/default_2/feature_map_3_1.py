import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TripleInterleavedEncodingWithStarAndCompleteEntanglement(BaseFeatureMap):
    """
    Triple Interleaved Encoding with Star and Complete Graph Entanglement Feature Map.

    This feature map encodes an 80-dimensional input vector x onto a 10-qubit system using three successive encoding layers
    interleaved with global entanglement and fixed permutation operators. Each qubit receives 8 features (using the mapping:
    f_{q+10*r} for qubit q and rotation index r = 0,...,7) that are converted to rotation angles via multiplication by π.

    The circuit is constructed as follows:
      1. U_{rot,1}(x): For each qubit, apply 8 rotations with a cyclic pattern a₁: [R_x, R_y, R_x, R_y, ...].
      2. U_{ge,1}: Apply complete graph entanglement via CZ gates between every pair of qubits.
      3. P₁: Apply a fixed permutation operator (implemented via SWAP gates) to reshuffle the qubit assignments.
      4. U_{rot,2}(x): Re-upload the same features with a new cyclic pattern a₂: [R_z, R_x, R_z, R_x, ...].
      5. U_{ge,2-star}: Apply star entanglement by entangling a hub qubit (qubit 0) with all other qubits.
      6. P₂: Apply a second fixed permutation operator (via SWAP gates) to further remap the qubits.
      7. U_{rot,3}(x): Re-upload the features with a third cyclic pattern a₃: [R_y, R_z, R_y, R_z, ...].
      8. U_{ge,3}: Apply a final complete graph entanglement via CZ gates between every pair of qubits.

    Overall, the state prepared is given by:
      |Φ(x)⟩ = U_{ge,3} · U_{rot,3}(x) · P₂ · U_{ge,2-star} · U_{rot,2}(x) · P₁ · U_{ge,1} · U_{rot,1}(x) |0⟩^(⊗10)

    The input x must be an 80-dimensional numpy array with each element normalized to [0, 1].
    """

    def __init__(self, n_qubits: int = 10, permutation1: list = None, permutation2: list = None) -> None:
        """
        Initialize the Triple Interleaved Encoding with Star and Complete Graph Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits (default: 10).
            permutation1 (list, optional): The target permutation for the first reordering operator P₁. Must be a permutation
                                           of 0, 1, ..., n_qubits-1. Default is the reverse ordering.
            permutation2 (list, optional): The target permutation for the second reordering operator P₂. Must be a permutation
                                           of 0, 1, ..., n_qubits-1. Default is a cyclic shift to the right by one.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set default permutation for P₁: reverse order
        if permutation1 is None:
            self.permutation1 = list(range(n_qubits))[::-1]
        else:
            if sorted(permutation1) != list(range(n_qubits)):
                raise ValueError("permutation1 must be a permutation of 0 to n_qubits-1")
            self.permutation1 = permutation1

        # Set default permutation for P₂: cyclic shift to the right by one
        if permutation2 is None:
            self.permutation2 = [n_qubits - 1] + list(range(n_qubits - 1))
        else:
            if sorted(permutation2) != list(range(n_qubits)):
                raise ValueError("permutation2 must be a permutation of 0 to n_qubits-1")
            self.permutation2 = permutation2

        # Precompute SWAP gate sequences for each permutation operator
        self.swap_gates_p1 = self._compute_swap_gates(self.permutation1)
        self.swap_gates_p2 = self._compute_swap_gates(self.permutation2)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates required to achieve the target permutation.

        Args:
            target (list): The desired permutation of qubit indices.
        Returns:
            List of tuples, where each tuple (i, j) represents a SWAP operation on wires i and j.
        """
        swap_gates = []
        current_order = list(range(self.n_qubits))
        for i in range(self.n_qubits):
            while current_order[i] != target[i]:
                j = current_order.index(target[i])
                swap_gates.append((i, j))
                # Swap the elements in the current order to reflect the SWAP operation
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit is constructed by sequentially applying:
          1. U_{rot,1}(x): First encoding layer with rotation pattern [R_x, R_y, R_x, R_y, ...].
          2. U_{ge,1}: Complete graph entanglement (CZ between every pair of qubits).
          3. P₁: Fixed permutation operator (via SWAP gates) as defined by permutation1.
          4. U_{rot,2}(x): Second encoding layer with rotation pattern [R_z, R_x, R_z, R_x, ...].
          5. U_{ge,2-star}: Star entanglement with hub qubit 0 (CZ between qubit 0 and all others).
          6. P₂: Second fixed permutation operator (via SWAP gates) as defined by permutation2.
          7. U_{rot,3}(x): Third encoding layer with rotation pattern [R_y, R_z, R_y, R_z, ...].
          8. U_{ge,3}: Final complete graph entanglement (CZ between every pair of qubits).

        Args:
            x (np.ndarray): Input data sample with 80 features (each in [0, 1]).
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        num_rotations = 8  # Each qubit gets 8 rotation gates

        # U_{rot,1}(x): First encoding with pattern [R_x, R_y, R_x, R_y, ...]
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

        # U_{ge,1}: Complete graph entanglement using CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # P₁: Fixed permutation operator via SWAP gates (using swap_gates_p1)
        for (i, j) in self.swap_gates_p1:
            qml.SWAP(wires=[i, j])

        # U_{rot,2}(x): Second encoding with pattern [R_z, R_x, R_z, R_x, ...]
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RX(phi=angle, wires=[q])

        # U_{ge,2-star}: Star entanglement with hub qubit 0 (entangle qubit 0 with all others)
        hub = 0
        for q in range(self.n_qubits):
            if q != hub:
                qml.CZ(wires=[hub, q])

        # P₂: Second fixed permutation operator via SWAP gates (using swap_gates_p2)
        for (i, j) in self.swap_gates_p2:
            qml.SWAP(wires=[i, j])

        # U_{rot,3}(x): Third encoding with pattern [R_y, R_z, R_y, R_z, ...]
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RY(phi=angle, wires=[q])
                else:
                    qml.RZ(phi=angle, wires=[q])

        # U_{ge,3}: Final complete graph entanglement using CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
