import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Rank-Permutation Interleaved Dual-Phase Encoding with Post-Global Re-Encoding and Hierarchical Entanglement feature map.

    This feature map implements the following layered encoding procedure on an 80-dimensional input vector:
      1. Reordering: The 80-dimensional PCA-reduced data is first reordered using a fixed permutation (by default the identity permutation),
         so that each qubit is assigned an 8-feature patch that balances high-variance and low-variance components. In particular,
         each qubit q is assigned the patch: [ x_permuted[q], x_permuted[q + n_qubits], ..., x_permuted[q + 7*n_qubits] ].
      2. Initial Rotation Layer: For each qubit, the first four features of its patch are embedded via rotations with the cyclic order
         (R_x, R_y, R_z, R_x), where the rotation angle is π times the feature value.
      3. Local Entanglement: Qubits are grouped into two clusters (first half and second half) and complete intra-cluster
         entanglement is implemented by applying controlled-Z (CZ) gates between every pair of qubits within each cluster.
      4. Intermediate Rotation Layer: For each qubit, the remaining four features of its patch are encoded via rotations
         with the cyclic order (R_y, R_z, R_x, R_y).
      5. Global Entanglement: Hierarchical entanglement is applied by executing CZ gates between every qubit in the first cluster
         and every qubit in the second cluster to capture inter-cluster correlations.
      6. Post-Global Re-Encoding: Finally, a re-encoding layer is applied to each qubit using the entire 8-feature patch with a
         cyclic rotation order (R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x) to capture higher-order correlations.

    Note: Although this design does not inherently depend on the number of qubits, it is configured to work with a simulator of 10 qubits
    (and consequently an input dimension of 80, since each qubit receives 8 features).
    """
    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits. The input dimension must equal 8 * n_qubits (80 for 10 qubits).
            permutation (np.ndarray, optional): A fixed permutation array of length 8*n_qubits used to reorder the input data.
                Defaults to the identity permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if permutation is None:
            # Default fixed permutation: identity permutation (i.e., no reordering).
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Rank-Permutation Interleaved Dual-Phase Encoding with Post-Global Re-Encoding and Hierarchical Entanglement feature map.

        The input x is an 80-dimensional NumPy array with values in [0.0, 1.0].
        Steps:
          1. Reorder x using the fixed permutation so that each qubit q is assigned an 8-feature patch:
                patch^(q) = [ x_permuted[q + n_qubits * j] for j in range(8) ].
          2. Apply an initial rotation layer on each qubit using the first four patch features with rotations
             in order: R_x, R_y, R_z, R_x.
          3. Perform local entanglement by grouping qubits into two clusters (e.g., [0,...,n_qubits/2-1] and [n_qubits/2,...,n_qubits-1])
             and applying CZ gates between every pair within each cluster.
          4. Apply an intermediate rotation layer on each qubit using the remaining four patch features with rotations
             in order: R_y, R_z, R_x, R_y.
          5. Execute global entanglement by applying CZ gates between every qubit in the first cluster and every qubit in the second cluster.
          6. Finally, apply a post-global re-encoding rotation layer on each qubit using the entire 8-feature patch with rotations
             in order: R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x.

        Args:
            x (np.ndarray): Input data of shape (8*n_qubits,), here expected to be (80,).
        """
        
        # Step 0: Reorder the input using the fixed permutation
        x_permuted = x[self.permutation]

        # Extract an 8-feature patch for each qubit.
        # For qubit q, the patch is: [ x_permuted[q], x_permuted[q + n_qubits], ..., x_permuted[q + 7*n_qubits] ]
        patches = [x_permuted[q::self.n_qubits] for q in range(self.n_qubits)]

        # Step 1: Initial Rotation Layer (using the first 4 features) with order: R_x, R_y, R_z, R_x
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RX(phi=np.pi * patch[0], wires=[q])
            qml.RY(phi=np.pi * patch[1], wires=[q])
            qml.RZ(phi=np.pi * patch[2], wires=[q])
            qml.RX(phi=np.pi * patch[3], wires=[q])

        # Step 2: Local Entanglement within clusters
        cluster1 = list(range(0, self.n_qubits // 2))
        cluster2 = list(range(self.n_qubits // 2, self.n_qubits))
        for cluster in [cluster1, cluster2]:
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    qml.CZ(wires=[cluster[i], cluster[j]])

        # Step 3: Intermediate Rotation Layer (using the remaining 4 features) with order: R_y, R_z, R_x, R_y
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RY(phi=np.pi * patch[4], wires=[q])
            qml.RZ(phi=np.pi * patch[5], wires=[q])
            qml.RX(phi=np.pi * patch[6], wires=[q])
            qml.RY(phi=np.pi * patch[7], wires=[q])

        # Step 4: Global Entanglement between clusters
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])

        # Step 5: Post-Global Re-Encoding Rotation Layer using all 8 patch features with order:
        #         R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RZ(phi=np.pi * patch[0], wires=[q])
            qml.RX(phi=np.pi * patch[1], wires=[q])
            qml.RY(phi=np.pi * patch[2], wires=[q])
            qml.RZ(phi=np.pi * patch[3], wires=[q])
            qml.RX(phi=np.pi * patch[4], wires=[q])
            qml.RY(phi=np.pi * patch[5], wires=[q])
            qml.RZ(phi=np.pi * patch[6], wires=[q])
            qml.RX(phi=np.pi * patch[7], wires=[q])
