import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Pairwise-Quad Encoding with Multi-Scale Interleaved Entanglement feature map.

    This feature map is designed to process an 80-dimensional PCA-reduced input by first reordering the features
    according to a fixed permutation. The reordered features are split into 10 patches (one per qubit), with each patch
    containing 8 features. Each patch is divided into two groups of 4 features. Within each group, the 4 features are
    further subdivided into two 2-feature pairs. The encoding scheme is as follows:

      For Group 2 (corresponding to the first 4 features of the patch):
        - Pair 2A (features 1 & 2): Apply rotations (R_x, R_y) with angles π*x.
        - Immediately apply a pair-level local entanglement layer (ring of nearest-neighbor CZ gates).
        - Pair 2B (features 3 & 4): Apply rotations (R_z, R_x) with angles π*x.
        - Immediately apply a pair-level local entanglement layer (ring of nearest-neighbor CZ gates).
        - Follow with an intra-group entanglement layer (next-nearest neighbor CZ gates) to aggregate the pair-level information.

      For Group 1 (corresponding to the last 4 features of the patch):
        - Pair 1A (features 5 & 6): Apply rotations (R_y, R_z) with angles π*x.
        - Immediately apply a pair-level local entanglement layer (ring of nearest-neighbor CZ gates).
        - Pair 1B (features 7 & 8): Apply rotations (R_x, R_y) with angles π*x.
        - Immediately apply a pair-level local entanglement layer (ring of nearest-neighbor CZ gates).
        - Follow with an intra-group entanglement layer (next-nearest neighbor CZ gates).

      Finally, a hierarchical global entanglement layer (implemented in a tree-like structure) interconnects all qubits to fuse
      the multi-scale representations. 

    Note: This implementation assumes an input vector of length 8*n_qubits (e.g., 80 for 10 qubits) and applies an optional
    robust min-max normalization followed by a fixed feature permutation.
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None, normalize: bool = True) -> None:
        """Initialize the Hybrid Pairwise-Quad Encoding feature map.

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
        """Create the quantum circuit for Hybrid Pairwise-Quad Encoding with Multi-Scale Interleaved Entanglement.
        
        The circuit workflow is:
          1. Optionally apply robust min-max normalization to the 80-dimensional input vector.
          2. Reorder the input features using a fixed permutation and split them into 10 patches (8 features per qubit).
          3. For each qubit (patch), divide the 8 features into two groups (Group 2: features 1-4, Group 1: features 5-8).
             Each group is further split into two 2-feature pairs with fixed cyclic rotation orders:
               - Group 2, Pair 2A (features 1 & 2): (R_x, R_y)
               - Group 2, Pair 2B (features 3 & 4): (R_z, R_x)
               - Group 1, Pair 1A (features 5 & 6): (R_y, R_z)
               - Group 1, Pair 1B (features 7 & 8): (R_x, R_y)
          4. After each 2-feature pair encoding, apply a local entanglement layer using a ring of nearest-neighbor CZ gates.
          5. After processing each group, apply an intra-group entanglement layer using next-nearest neighbor CZ gates.
          6. Finally, apply a hierarchical global entanglement layer (tree structure) across all qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        # Step 1: Robust min-max normalization if enabled
        if self.normalize:
            epsilon = 1e-8
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + epsilon)

        # Step 2: Apply fixed permutation and split into 8-feature patches for each qubit
        x_permuted = x[self.permutation]
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # ------------------------------
        # Process Group 2: Features 1-4 (indices 0-3 in 0-indexing)
        # ------------------------------
        # Pair 2A: Features 1 & 2 using rotations (R_x, R_y)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle_a1 = np.pi * patch[0]
            angle_a2 = np.pi * patch[1]
            qml.RX(phi=angle_a1, wires=[q])
            qml.RY(phi=angle_a2, wires=[q])
        # Immediate local entanglement after Pair 2A: ring connectivity
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Pair 2B: Features 3 & 4 using rotations (R_z, R_x)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle_b1 = np.pi * patch[2]
            angle_b2 = np.pi * patch[3]
            qml.RZ(phi=angle_b1, wires=[q])
            qml.RX(phi=angle_b2, wires=[q])
        # Immediate local entanglement after Pair 2B: ring connectivity
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Intra-group entanglement for Group 2: use next-nearest neighbor coupling
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CZ(wires=[q, target])

        # ------------------------------
        # Process Group 1: Features 5-8 (indices 4-7 in 0-indexing)
        # ------------------------------
        # Pair 1A: Features 5 & 6 using rotations (R_y, R_z)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle_a = np.pi * patch[4]
            angle_b = np.pi * patch[5]
            qml.RY(phi=angle_a, wires=[q])
            qml.RZ(phi=angle_b, wires=[q])
        # Immediate local entanglement after Pair 1A: ring connectivity
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Pair 1B: Features 7 & 8 using rotations (R_x, R_y)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle_a = np.pi * patch[6]
            angle_b = np.pi * patch[7]
            qml.RX(phi=angle_a, wires=[q])
            qml.RY(phi=angle_b, wires=[q])
        # Immediate local entanglement after Pair 1B: ring connectivity
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Intra-group entanglement for Group 1: use next-nearest neighbor coupling
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CZ(wires=[q, target])

        # ------------------------------
        # Global Hierarchical Entanglement Layer: Tree-like connectivity
        # ------------------------------
        def apply_tree_entanglement(wires_list: list) -> None:
            """Recursively apply entanglement between partitions of qubits."""
            if len(wires_list) <= 1:
                return
            mid = len(wires_list) // 2
            left = wires_list[:mid]
            right = wires_list[mid:]
            # Entangle the first qubit of the left group with the first qubit of the right group
            qml.CZ(wires=[left[0], right[0]])
            apply_tree_entanglement(left)
            apply_tree_entanglement(right)

        all_wires = list(range(self.n_qubits))
        apply_tree_entanglement(all_wires)
