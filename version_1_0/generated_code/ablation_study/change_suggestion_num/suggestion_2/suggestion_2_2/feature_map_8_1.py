import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Interleaved Blockwise Encoding with Distributed Local Entanglement feature map.

    This feature map processes an 80-dimensional PCA-reduced input by first reordering the features with a fixed
    permutation. The reordered vector is split into 10 patches (one for each qubit) with 8 features per patch.
    Each patch is divided into two contiguous groups of 4 features. 

    The first group is encoded using rotation gates in the fixed cyclic order (R_x, R_y, R_z, R_x), where
    each rotation angle is computed as π multiplied by the corresponding normalized feature value. Immediately after
    this encoding, a lightweight local entanglement layer is applied, forming a ring of CZ gates connecting
    nearest neighbors. 

    Next, the second group is encoded using a second fixed rotation sequence (R_y, R_z, R_x, R_y), followed by
    another round of local entanglement via a ring of CZ gates. Finally, a hierarchical global entanglement layer
    is applied using CZ gates in a tree-like structure to integrate the locally enriched states into a robust quantum
    kernel for QSVM classification.

    Formula:
      |Φ(x)> = U_global [ ⨂_{q=1}^{10} ( U_local^(2) ∏_{j=5}^{8} R_{v_j}(π x^(q)_j)  U_local^(1) ∏_{j=1}^{4} R_{u_j}(π x^(q)_j) ) ] |0>^(⊗10)
    where (u₁, u₂, u₃, u₄) = (R_x, R_y, R_z, R_x) and (v₁, v₂, v₃, v₄) = (R_y, R_z, R_x, R_y).
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Interleaved Blockwise Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional PCA input, n_qubits should be 10.
            permutation (np.ndarray, optional): A fixed permutation array of length 8*n_qubits to reorder the input features.
                If None, the identity permutation is used. 
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if permutation is None:
            # Identity permutation for 8*n_qubits features (e.g., 80 features for 10 qubits)
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for Interleaved Blockwise Encoding with Distributed Local Entanglement.

        The circuit performs the following steps:
          1. Reorder the 80-dimensional input using a fixed permutation.
          2. Split the permuted input into 10 patches, each containing 8 features (2 groups of 4 features per qubit).
          3. First rotation block: On each qubit, encode the first group (features 0-3) using rotations in the order:
             R_x, R_y, R_z, R_x with angles computed as π * feature_value.
          4. Apply a local entanglement layer: a ring of CZ gates connecting neighboring qubits.
          5. Second rotation block: On each qubit, encode the second group (features 4-7) using rotations in the order:
             R_y, R_z, R_x, R_y with angles computed as π * feature_value.
          6. Apply a second local entanglement layer (ring of CZ gates).
          7. Apply a hierarchical global entanglement layer using a tree-like structure of CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        # Step 1: Reorder the input features using the fixed permutation
        x_permuted = x[self.permutation]

        # Step 2: Split the permuted input into patches (8 features per qubit)
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Step 3: First rotation block for each qubit using the first 4 features
        # Rotation order: R_x, R_y, R_z, R_x
        first_rotation_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX]
        for q in range(self.n_qubits):
            for i, rotation_gate in enumerate(first_rotation_sequence):
                angle = np.pi * patches[q][i]
                rotation_gate(phi=angle, wires=[q])

        # Step 4: First local entanglement layer: Apply a ring of CZ gates connecting nearest neighbors
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 5: Second rotation block for each qubit using the last 4 features
        # Rotation order: R_y, R_z, R_x, R_y
        second_rotation_sequence = [qml.RY, qml.RZ, qml.RX, qml.RY]
        for q in range(self.n_qubits):
            for j, rotation_gate in enumerate(second_rotation_sequence):
                angle = np.pi * patches[q][4 + j]
                rotation_gate(phi=angle, wires=[q])

        # Step 6: Second local entanglement layer: Again, apply a ring of nearest-neighbor CZ gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 7: Hierarchical global entanglement layer using a tree-like structure
        def apply_tree_entanglement(wires: list) -> None:
            """Recursively apply CZ gates in a tree-like structure among the provided wires."""
            if len(wires) <= 1:
                return
            mid = len(wires) // 2
            left = wires[:mid]
            right = wires[mid:]
            # Entangle the two clusters by applying a CZ gate between the first qubit of each cluster
            qml.CZ(wires=[left[0], right[0]])
            apply_tree_entanglement(left)
            apply_tree_entanglement(right)

        all_wires = list(range(self.n_qubits))
        apply_tree_entanglement(all_wires)