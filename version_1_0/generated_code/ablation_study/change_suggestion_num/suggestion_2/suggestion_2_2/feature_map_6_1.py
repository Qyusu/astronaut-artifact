import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Granular Pairwise Encoding with Optimized Alternating Local Entanglement feature map.

    This feature map reorganizes an 80-dimensional PCA-reduced input vector using a fixed permutation that leverages
    both PCA variance ranking and pairwise feature correlation. Each qubit is assigned an 8-feature patch, which is
    subdivided into four sub-blocks (each encoding 2 features) as follows:

      Block 1:
        - Rotations: R_x and R_y (using features 1 and 2, respectively).
      Block 2:
        - Rotations: R_z and R_x (using features 3 and 4).
      Block 3:
        - Rotations: R_y and R_z (using features 5 and 6).
      Block 4:
        - Rotations: R_z and R_y (using features 7 and 8).

    After each pairwise encoding block, a lightweight local entanglement layer is applied using nearest-neighbor CZ gates
    arranged in a ring topology. Finally, a global entanglement layer with complete CZ connectivity between
    qubit clusters aggregates the encoded features into a comprehensive quantum state.

    Each rotation gate is applied with an angle of π multiplied by the respective (normalized) feature value.
    Although the design is independent of the number of qubits, this implementation is intended for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Granular Pairwise Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            permutation (np.ndarray, optional): A fixed permutation array of length 8 * n_qubits to reorder the input features.
                Defaults to the identity permutation if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if permutation is None:
            # Default permutation: identity mapping
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Granular Pairwise Encoding feature map.

        The circuit proceeds as follows:
          1. Reorder the 80-dimensional input using a fixed permutation.
          2. Partition the permuted input into 10 patches, each of 8 features (one patch per qubit).
          3. For each of the 4 encoding blocks (p = 0, 1, 2, 3):
             a. For each qubit, apply a pair of rotations on its patch: 
                - Block 1 uses (R_x, R_y) on features {0, 1}.
                - Block 2 uses (R_z, R_x) on features {2, 3}.
                - Block 3 uses (R_y, R_z) on features {4, 5}.
                - Block 4 uses (R_z, R_y) on features {6, 7}.
                Each rotation uses an angle of π multiplied by the corresponding feature value.
             b. After the rotations, apply a local entanglement layer via CZ gates in a ring topology (nearest-neighbor entanglement).
          4. Apply a global entanglement layer by connecting qubit clusters (first half vs. second half) with CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g., (80,) for 10 qubits.
        """
        
        # Step 1: Reorder the input features using the fixed permutation
        x_permuted = x[self.permutation]

        # Step 2: Partition the input into patches (8 features per qubit)
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Define the rotation operations for each of the 4 encoding blocks
        # Block 1: (R_x, R_y)
        # Block 2: (R_z, R_x)
        # Block 3: (R_y, R_z)
        # Block 4: (R_z, R_y)
        rotation_blocks = [ (qml.RX, qml.RY),
                            (qml.RZ, qml.RX),
                            (qml.RY, qml.RZ),
                            (qml.RZ, qml.RY) ]

        # Step 3: Process each encoding block
        for block_index, (rot1, rot2) in enumerate(rotation_blocks):
            # Determine feature indices for the current block (each block encodes 2 features)
            feature_idx1 = 2 * block_index
            feature_idx2 = 2 * block_index + 1
            
            # Apply rotations for each qubit in the current block
            for q in range(self.n_qubits):
                patch = patches[q]
                # First rotation
                rot1(phi=np.pi * patch[feature_idx1], wires=[q])
                # Second rotation
                rot2(phi=np.pi * patch[feature_idx2], wires=[q])
            
            # Apply a local entanglement layer using a ring topology with nearest-neighbor CZ gates
            for q in range(self.n_qubits):
                next_qubit = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_qubit])

        # Step 4: Global entanglement layer with complete CZ connectivity across qubit clusters
        # For instance, split the qubits into two clusters: first half and second half
        mid = self.n_qubits // 2
        cluster1 = list(range(mid))
        cluster2 = list(range(mid, self.n_qubits))
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])
