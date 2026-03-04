import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Sequential Dual-Layer Encoding with Immediate Interleaved Entanglement feature map.

    This feature map assigns each qubit an 8-feature patch from an 80-dimensional PCA-reduced input using a fixed permutation.
    In the first layer, features 1–4 are encoded using a rotation sequence (R_x, R_y, R_z, R_x) with angles set to π times the
    normalized feature values. This is immediately followed by a local entanglement operation implemented with nearest-neighbor
    CZ gates. The second layer encodes features 5–8 using a cyclic rotation order (R_y, R_z, R_x, R_y) and is likewise followed
    by a local entanglement step. Finally, a hierarchical global entanglement layer interlinks the qubits across clusters, 
    fusing the locally processed information into a single quantum state.
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None, normalize: bool = True) -> None:
        """Initialize the Sequential Dual-Layer Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-feature input, n_qubits should be 10.
            permutation (np.ndarray, optional): A fixed permutation array of length 8*n_qubits to reorder the features.
                If None, the identity permutation is used.
            normalize (bool, optional): Whether to apply robust min-max normalization to the input features. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.normalize: bool = normalize
        if permutation is None:
            # Use the identity permutation for 8*n_qubits features (e.g., 80 features for 10 qubits)
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for Sequential Dual-Layer Encoding with Immediate Interleaved Entanglement.

        The circuit performs the following steps:
          1. Optionally applies robust min-max normalization to the input feature vector.
          2. Reorders the 80-dimensional input using a fixed permutation and splits it into 10 patches (8 features per qubit).
          3. First encoding layer: For each qubit, encodes features 1–4 using the rotation sequence (R_x, R_y, R_z, R_x)
             with angles equal to π * feature_value.
          4. Immediately applies a local entanglement layer using nearest-neighbor CZ gates (ring connectivity).
          5. Second encoding layer: For each qubit, encodes features 5–8 using the rotation sequence (R_y, R_z, R_x, R_y)
             with the same scaling approach.
          6. Immediately applies a second local entanglement layer using CZ gates.
          7. Applies a hierarchical global entanglement layer via a recursive tree structure of CZ gates to interlink qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        # Step 1: Robust normalization (min-max) if enabled
        if self.normalize:
            epsilon = 1e-8
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + epsilon)

        # Step 2: Reorder the features and split into patches (8 features per qubit)
        x_permuted = x[self.permutation]
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Step 3: First encoding layer (features 1–4) using rotation sequence: R_x, R_y, R_z, R_x
        first_rotation_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX]
        for q in range(self.n_qubits):
            for i, rotation_gate in enumerate(first_rotation_sequence):
                angle = np.pi * patches[q][i]
                rotation_gate(phi=angle, wires=[q])

        # Step 4: Immediate local entanglement layer after first encoding (ring of CZ gates)
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 5: Second encoding layer (features 5–8) using rotation sequence: R_y, R_z, R_x, R_y
        second_rotation_sequence = [qml.RY, qml.RZ, qml.RX, qml.RY]
        for q in range(self.n_qubits):
            for j, rotation_gate in enumerate(second_rotation_sequence):
                angle = np.pi * patches[q][4 + j]
                rotation_gate(phi=angle, wires=[q])

        # Step 6: Immediate local entanglement layer after second encoding (ring of CZ gates)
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
            qml.CZ(wires=[left[0], right[0]])
            apply_tree_entanglement(left)
            apply_tree_entanglement(right)

        all_wires = list(range(self.n_qubits))
        apply_tree_entanglement(all_wires)
