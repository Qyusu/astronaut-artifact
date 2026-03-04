import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Ultra-Interleaved Pairwise Encoding with Systematic Non-Commutative Rotations feature map.

    This feature map encodes an 80-dimensional input vector (obtained via PCA reduction) into a quantum circuit by:
      1. Reordering the features with a fixed permutation that balances critical PCA variance and feature correlations.
      2. Splitting the reordered features into patches of 8 features per qubit. For n_qubits qubits, the input dimension
         must be 8*n_qubits (e.g., 80 for 10 qubits).
      3. Dividing each 8-feature patch into four sequential sub-blocks (each with 2 features) and applying a fixed pair
         of rotation gates with angles computed as (scaling * π * feature_value). The rotation pairs for the sub-blocks are:
           - Sub-block 1: (Rₓ, R_y)
           - Sub-block 2: (R_z, Rₓ)
           - Sub-block 3: (R_y, R_z)
           - Sub-block 4: (Rₓ, R_y)
      4. After each 2-feature sub-block encoding, an immediate local entanglement layer is applied via a nearest-neighbor
         CZ gate ring, interleaving operations across qubits to capture intra-patch correlations.
      5. Finally, a hierarchical global entanglement layer (tree-like structure) fuses the individual qubit encodings
         into a highly expressive quantum feature map suitable for QSVM classification.

    Args:
        BaseFeatureMap (_type_): Base feature map class from which this implementation is derived.
    """

    def __init__(self, n_qubits: int, scaling: float = 1.0, permutation: np.ndarray = None, normalize: bool = True) -> None:
        """Initialize the Ultra-Interleaved Pairwise Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-feature input, n_qubits should be 10.
            scaling (float, optional): Fixed scaling constant λ used to multiply π in rotation angles. Defaults to 1.0.
            permutation (np.ndarray, optional): A fixed permutation array of length 8*n_qubits to reorder the features.
                If None, the identity permutation is used.
            normalize (bool, optional): Whether to apply min-max normalization to the input features. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.normalize: bool = normalize
        if permutation is None:
            # Identity permutation for 8*n_qubits features (e.g., 80 features for 10 qubits)
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Ultra-Interleaved Pairwise Encoding feature map.
        
        The circuit workflow is as follows:
          1. Optionally apply min-max normalization to the input vector.
          2. Reorder the input features using a fixed permutation and split them into patches of 8 features per qubit.
          3. For each qubit, the 8 features are divided into four sequential sub-blocks (each of size 2) with the following rotation pairs:
                - Sub-block 1 (features 1 & 2): (Rₓ, R_y)
                - Sub-block 2 (features 3 & 4): (R_z, Rₓ)
                - Sub-block 3 (features 5 & 6): (R_y, R_z)
                - Sub-block 4 (features 7 & 8): (Rₓ, R_y)
             Each rotation angle is computed as: angle = scaling * π * (feature value).
          4. After encoding each sub-block, a local entanglement layer via a nearest-neighbor CZ gate (ring connectivity) is applied.
          5. A final global entanglement layer with a hierarchical, tree-like structure fuses all qubit encodings.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        # Step 1: Apply min-max normalization if enabled
        if self.normalize:
            epsilon = 1e-8
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + epsilon)

        # Step 2: Reorder features using the fixed permutation and split into patches of 8 features per qubit
        x_permuted = x[self.permutation]
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Define the rotation pairs for each of the four sub-blocks
        # Each tuple corresponds to (first_rotation_gate, second_rotation_gate)
        rotation_pairs = [
            (qml.RX, qml.RY),  # Sub-block 1: (Rₓ, R_y)
            (qml.RZ, qml.RX),  # Sub-block 2: (R_z, Rₓ)
            (qml.RY, qml.RZ),  # Sub-block 3: (R_y, R_z)
            (qml.RX, qml.RY)   # Sub-block 4: (Rₓ, R_y)
        ]

        # Process each sub-block sequentially
        for p in range(4):
            # Apply the rotation pair for sub-block p for each qubit
            for q in range(self.n_qubits):
                patch = patches[q]
                # Feature indices for this sub-block: 2*p and 2*p+1 within the patch
                feature1 = patch[2 * p]
                feature2 = patch[2 * p + 1]
                # Compute rotation angles as: scaling * π * feature_value
                angle1 = self.scaling * np.pi * feature1
                angle2 = self.scaling * np.pi * feature2
                first_gate, second_gate = rotation_pairs[p]
                first_gate(phi=angle1, wires=[q])
                second_gate(phi=angle2, wires=[q])

            # Apply immediate local entanglement: Nearest-neighbor CZ gate ring
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])

        # Global hierarchical entanglement layer: tree-like structure to fuse qubit clusters
        def global_entangle(wires_list: list) -> None:
            """Recursively entangle groups of qubits in a tree structure."""
            if len(wires_list) <= 1:
                return
            mid = len(wires_list) // 2
            left = wires_list[:mid]
            right = wires_list[mid:]
            qml.CZ(wires=[left[0], right[0]])
            global_entangle(left)
            global_entangle(right)

        all_wires = list(range(self.n_qubits))
        global_entangle(all_wires)
