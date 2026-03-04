import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformGlobalStarFeatureMapWithCyclicPermutation(BaseFeatureMap):
    """Uniform Global Star Feature Map with Cyclic Permutation.

    This feature map applies a mild cyclic permutation to the 80-dimensional PCA-reduced feature vector, interleaving
    features in a round-robin fashion so that, for example, Block 1 receives features 1, 5, 9, ..., 77. The permuted
    vector is then split into four disjoint blocks of 20 features each. Within each block, a uniform 10-qubit circuit
    performs a dual-axis rotation sequence: an Rz rotation is applied first, followed by an Ry rotation. The rotation
    angles are computed as 2π multiplied by the feature value, an adaptive scaling factor Sₖ (derived from robust
    block-wise statistics), and a predetermined scaling hyperparameter λ that modulates the rotation amplitudes
    uniformly across all blocks. Following the rotations, a local star entanglement layer is applied via controlled-Z
    (CZ) gates from the central qubit (qubit 0) to all other qubits. Finally, a global star entanglement layer, again
    using CZ gates from the central qubit, integrates the block-level information.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 4, scaling_factors: list = None, lambda_scaling: float = 1.0, permutation: np.ndarray = None) -> None:
        """Initialize the Uniform Global Star Feature Map with Cyclic Permutation.

        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the 80-dimensional input into. Default is 4.
            scaling_factors (list, optional): A list of adaptive scaling factors [S₁, S₂, S₃, S₄] for each block.
                                              If None, each scaling factor defaults to 1.0.
            lambda_scaling (float, optional): A predetermined scaling hyperparameter (λ) to modulate the rotation amplitudes.
                                              Default is 1.0.
            permutation (np.ndarray, optional): A permutation array of length 80. If None, a default cyclic permutation is used.
                                                The default permutation interleaves the features so that
                                                Block 1 receives indices 0,4,8,...,76; Block 2 receives 1,5,9,...,77; etc.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.lambda_scaling = lambda_scaling

        if scaling_factors is None:
            self.scaling_factors = [1.0] * n_blocks
        else:
            self.scaling_factors = scaling_factors

        if permutation is None:
            # Create default cyclic permutation:
            # Block 1: indices 0, 4, 8, ..., 76
            # Block 2: indices 1, 5, 9, ..., 77
            # Block 3: indices 2, 6, 10, ..., 78
            # Block 4: indices 3, 7, 11, ..., 79
            perm = []
            for block in range(4):
                for i in range(20):
                    perm.append(block + 4 * i)
            self.permutation = np.array(perm)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Global Star Feature Map with Cyclic Permutation.

        Steps:
          1. Apply the cyclic permutation P to the input vector x to obtain y.
          2. Split y into 4 disjoint blocks of 20 features each.
          3. For each block k (k = 0,1,2,3), and for each qubit j (j = 0,...,9):
                 - Compute the rotation angles as follows:
                     angle_rz = 2π * λ * Sₖ * f, where f is the (2j)th feature in the block.
                     angle_ry = 2π * λ * Sₖ * f', where f' is the (2j+1)th feature in the block.
                 - Apply an RZ rotation followed by an Ry rotation on qubit j using these angles.
          4. After the rotations in each block, apply a local star entanglement layer using CZ gates from qubit 0
             to all other qubits.
          5. Finally, apply a global star entanglement layer (again using CZ gates from qubit 0 to all other qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Step 1: Apply cyclic permutation
        y = x[self.permutation]

        # Step 2: Process each block
        for block in range(self.n_blocks):
            # Extract block features: each block has 20 features
            block_features = y[20 * block : 20 * (block + 1)]
            S_k = self.scaling_factors[block]
            
            # For each of the 10 qubits, apply dual-axis rotations
            for j in range(self.n_qubits):
                # For qubit j, the two features are:
                #   f_{k,2j-1} -> block_features[2*j] and f_{k,2j} -> block_features[2*j+1]
                angle_rz = 2 * np.pi * self.lambda_scaling * S_k * block_features[2 * j]
                angle_ry = 2 * np.pi * self.lambda_scaling * S_k * block_features[2 * j + 1]
                qml.RZ(phi=angle_rz, wires=[j])
                qml.RY(phi=angle_ry, wires=[j])
            
            # Apply local star entanglement: CZ from central qubit (qubit 0) to all other qubits
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
        
        # Step 3: Apply global star entanglement across all qubits
        for target in range(1, self.n_qubits):
            qml.CZ(wires=[0, target])
