import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Optimized Pairwise Encoding with Immediate Local Entanglement feature map.

    This feature map processes 80-dimensional PCA-reduced data by first reordering the features using a fixed permutation.
    Each qubit is assigned an 8-feature patch that is divided into four consecutive sub-blocks of 2 features each. For each sub-block
    a predetermined cyclic sequence of rotations is applied with angles scaled by π. The rotation pairs are chosen as follows:
      - Sub-block 1: (R_x, R_y)
      - Sub-block 2: (R_z, R_x)
      - Sub-block 3: (R_y, R_z)
      - Sub-block 4: (R_x, R_y)
    Immediately following each pairwise encoding, a local entanglement layer is applied using a ring of nearest-neighbor CZ gates.
    Finally, a hierarchical global entanglement layer interconnects the qubits via a tree-like CZ structure.
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None, normalize: bool = True) -> None:
        """Initialize the Optimized Pairwise Encoding feature map.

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
        """Create the quantum circuit for Optimized Pairwise Encoding with Immediate Local Entanglement.

        The circuit performs the following operations:
          1. Optionally applies robust min-max normalization to the input feature vector.
          2. Reorders the 80-dimensional input using a fixed permutation and splits it into 10 patches (8 features per qubit).
          3. Divides each patch into four sub-blocks of 2 features and applies a predetermined cyclic rotation sequence:
             - For sub-block 1: apply (R_x, R_y) with angles π*x, for sub-block 2: (R_z, R_x),
             - For sub-block 3: (R_y, R_z), and for sub-block 4: (R_x, R_y).
          4. Immediately after encoding each sub-block, applies a local entanglement layer using nearest-neighbor CZ gates in a ring topology.
          5. Finally, applies a hierarchical global entanglement layer via a tree-like structure of CZ gates to interconnect all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        # Step 1: Robust min-max normalization if enabled
        if self.normalize:
            epsilon = 1e-8
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + epsilon)

        # Step 2: Reorder features using the fixed permutation and split into 8-feature patches for each qubit
        x_permuted = x[self.permutation]
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Define the rotation sequences for each sub-block (each sub-block has 2 features):
        # Sub-block 1: (R_x, R_y)
        # Sub-block 2: (R_z, R_x)
        # Sub-block 3: (R_y, R_z)
        # Sub-block 4: (R_x, R_y)
        subblock_rotations = [
            [qml.RX, qml.RY],
            [qml.RZ, qml.RX],
            [qml.RY, qml.RZ],
            [qml.RX, qml.RY]
        ]

        # Process each sub-block for all qubits with immediate local entanglement
        for p in range(4):
            # Apply rotations for sub-block p
            for q in range(self.n_qubits):
                patch = patches[q]
                # Each sub-block consists of 2 features
                for j in range(2):
                    angle = np.pi * patch[p * 2 + j]
                    # Apply the j-th rotation in the p-th sub-block on qubit q
                    subblock_rotations[p][j](phi=angle, wires=[q])

            # Immediate Local Entanglement Layer: Apply CZ gates in a ring of nearest-neighbor connectivity
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

        # Hierarchical Global Entanglement Layer: Recursively entangle qubits in a tree-like structure
        def apply_tree_entanglement(wires_list: list) -> None:
            if len(wires_list) <= 1:
                return
            mid = len(wires_list) // 2
            left = wires_list[:mid]
            right = wires_list[mid:]
            qml.CZ(wires=[left[0], right[0]])
            apply_tree_entanglement(left)
            apply_tree_entanglement(right)

        all_wires = list(range(self.n_qubits))
        apply_tree_entanglement(all_wires)
