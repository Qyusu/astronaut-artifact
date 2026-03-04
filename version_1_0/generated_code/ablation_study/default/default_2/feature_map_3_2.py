import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TripleReuploadingFeatureMapWithBipartiteAndStarEntanglements(BaseFeatureMap):
    """
    Triple Re-uploading Feature Map with Bipartite and Star Entanglements.

    This feature map encodes an 80-dimensional input vector x onto a 10-qubit circuit using three successive encoding layers
    interleaved with different entanglement schemes:
      1. U_rot,1(x): For each qubit, apply 8 rotations with angles π·f, using a cyclic pattern a₁(r): [R_x, R_y, R_x, R_y, ...].
      2. U_ge,1-star: Star entanglement by applying CZ gates between a hub qubit (qubit 0) and all other qubits.
      3. U_swap: A fixed swap operator that exchanges qubit pairs (0↔5, 1↔6, 2↔7, 3↔8, 4↔9).
      4. U_rot,2(x): Second encoding round with cyclic pattern a₂(r): [R_z, R_x, R_z, R_x, ...].
      5. U_ge,2-bipartite: Bipartite entanglement within two groups (qubits 0–4 and qubits 5–9 separately).
      6. P: A fixed permutation operator applied via a sequence of SWAP gates.
      7. U_rot,3(x): Third encoding round with cyclic pattern a₃(r): [R_y, R_z, R_y, R_z, ...].
      8. U_ge,3: Final complete graph entanglement among all qubits via CZ gates.

    The overall circuit implements the state preparation:
      |Φ(x)⟩ = U_ge,3 · U_rot,3(x) · P · U_ge,2-bipartite · U_rot,2(x) · U_swap · U_ge,1-star · U_rot,1(x) |0⟩^(⊗10).

    The input x is an 80-dimensional numpy array with values in [0, 1].
    """

    def __init__(self, n_qubits: int = 10, permutation: list = None) -> None:
        """
        Initialize the Triple Re-uploading Feature Map with Bipartite and Star Entanglements.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation (list, optional): Target permutation for the fixed permutation operator P.
                                          Must be a permutation of 0,...,n_qubits-1. If None, a default reverse order is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set default permutation if not provided: reverse ordering.
        if permutation is None:
            self.permutation = list(range(n_qubits))[::-1]
        else:
            if sorted(permutation) != list(range(n_qubits)):
                raise ValueError("permutation must be a rearrangement of range(n_qubits)")
            self.permutation = permutation

        # Precompute swap gates for the fixed permutation operator P
        self.swap_gates_P = self._compute_swap_gates(self.permutation)

    def _compute_swap_gates(self, target: list) -> list:
        """
        Compute the sequence of SWAP gates required to transform the qubits from the identity ordering
        to the target permutation.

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
                # Perform the swap in the current ordering
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Triple Re-uploading Feature Map with Bipartite and Star Entanglements.

        The circuit is built following these sequential steps:
          1. U_rot,1(x): First encoding layer with cyclic rotations [R_x, R_y, R_x, R_y, ...].
          2. U_ge,1-star: Star entanglement with hub qubit 0 (apply CZ between qubit 0 and all others).
          3. U_swap: Fixed swap operator exchanging qubit pairs (0↔5, 1↔6, 2↔7, 3↔8, 4↔9).
          4. U_rot,2(x): Second encoding layer with cyclic rotations [R_z, R_x, R_z, R_x, ...].
          5. U_ge,2-bipartite: Bipartite entanglement within two groups (qubits 0–4 and qubits 5–9).
          6. P: Fixed permutation operator applied via precomputed SWAP gates.
          7. U_rot,3(x): Third encoding layer with cyclic rotations [R_y, R_z, R_y, R_z, ...].
          8. U_ge,3: Final complete graph entanglement with CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values in [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        num_rotations = 8  # Since 80 features are split over 10 qubits

        # U_rot,1(x): First encoding layer with pattern [R_x, R_y, R_x, R_y, ...]
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

        # U_ge,1-star: Star entanglement with hub qubit 0
        for q in range(1, self.n_qubits):
            qml.CZ(wires=[0, q])

        # U_swap: Fixed swap operator swapping qubit pairs (0,5), (1,6), (2,7), (3,8), (4,9)
        if self.n_qubits == 10:
            swap_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
            for (q1, q2) in swap_pairs:
                qml.SWAP(wires=[q1, q2])
        else:
            # For qubit counts other than 10, U_swap is not defined.
            pass

        # U_rot,2(x): Second encoding layer with pattern [R_z, R_x, R_z, R_x, ...]
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RX(phi=angle, wires=[q])

        # U_ge,2-bipartite: Bipartite entanglement within two groups
        # First group: qubits 0 to 4
        for i in range(0, self.n_qubits // 2):
            for j in range(i + 1, self.n_qubits // 2):
                qml.CZ(wires=[i, j])
        # Second group: qubits 5 to 9
        for i in range(self.n_qubits // 2, self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # P: Fixed permutation operator applied via precomputed SWAP gates
        for (i, j) in self.swap_gates_P:
            qml.SWAP(wires=[i, j])

        # U_rot,3(x): Third encoding layer with pattern [R_y, R_z, R_y, R_z, ...]
        for q in range(self.n_qubits):
            for r in range(num_rotations):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RY(phi=angle, wires=[q])
                else:
                    qml.RZ(phi=angle, wires=[q])

        # U_ge,3: Final complete graph entanglement among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
