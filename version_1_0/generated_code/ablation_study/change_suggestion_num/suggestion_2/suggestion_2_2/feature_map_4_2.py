import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Balanced Permutation Hierarchical Encoding with Extended Post-Global Re-Encoding feature map.

    This feature map implements a layered encoding strategy for an 80-dimensional input vector (assumed to be reduced via PCA),
    where each of 10 qubits is assigned an 8-feature patch. The procedure is as follows:
      1. Reordering: The 80-dimensional input is permuted using a fixed permutation (by default the identity), so that 
         each qubit q receives a patch: [ x_permuted[q], x_permuted[q + n_qubits], ..., x_permuted[q + 7*n_qubits] ].
      2. Initial Rotation Layer: For each qubit, the first 4 features of the patch are embedded using rotations in the order:
         Rₓ, R_y, R_z, Rₓ, with angles equal to π times the corresponding feature value.
      3. Local Entanglement: Qubits are grouped into two clusters (e.g. first 5 qubits and last 5 qubits) and all pairs within
         each cluster are entangled using CZ gates.
      4. Second Encoding Layer: For each qubit, the remaining 4 features are encoded using rotations in the order:
         R_y, R_z, Rₓ, R_y.
      5. Global Entanglement: CZ gates are applied between every qubit in the first cluster and every qubit in the second cluster
         to introduce inter-cluster correlations.
      6. Extended Post-Global Re-Encoding: Finally, each qubit undergoes two re-encoding sublayers:
           - The first sublayer re-encodes the first 4 features with rotations: R_z, Rₓ, R_y, R_z.
           - The second sublayer re-encodes the last 4 features with rotations: Rₓ, R_z, R_y, Rₓ.

    All rotations use an angle of π multiplied by the corresponding normalized feature value.

    Note: While the design is independent of the number of qubits, it is intended for execution on a 10-qubit simulator (with input dimension 80).
    """
    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Balanced Permutation Hierarchical Encoding with Extended Post-Global Re-Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. The input dimension must equal 8 * n_qubits (80 for 10 qubits).
            permutation (np.ndarray, optional): A fixed permutation array of length 8 * n_qubits to reorder the input data.
                Defaults to the identity permutation if None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if permutation is None:
            # Default permutation: identity (no reordering)
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Balanced Permutation Hierarchical Encoding with Extended Post-Global Re-Encoding feature map.

        The procedure is as follows:
          1. Reorder the input vector using the fixed permutation so that each qubit q obtains an 8-feature patch:
             patch^(q) = [ x_permuted[q + n_qubits * j] for j in range(8) ].
          2. For each qubit, apply an initial rotation layer on the first 4 features using rotations in the order:
             Rₓ, R_y, R_z, Rₓ.
          3. Apply local entanglement by grouping qubits into two clusters and applying CZ gates between every pair within each cluster.
          4. For each qubit, apply a second encoding layer on the remaining 4 features using rotations in the order:
             R_y, R_z, Rₓ, R_y.
          5. Apply global entanglement by executing CZ gates between every qubit in the first cluster and every qubit in the second cluster.
          6. Apply an extended post-global re-encoding in two sublayers:
             a. Re-encode the first 4 features with rotations in the order R_z, Rₓ, R_y, R_z.
             b. Re-encode the last 4 features with rotations in the order Rₓ, R_z, R_y, Rₓ.

        Each rotation uses an angle of π multiplied by the corresponding feature value.

        Args:
            x (np.ndarray): Input data of shape (8 * n_qubits,), expected to be (80,) for 10 qubits.
        """
        
        # Step 0: Reorder the input data using the fixed permutation
        x_permuted = x[self.permutation]
        
        # Divide the input into patches: each qubit gets 8 features
        patches = [x_permuted[q::self.n_qubits] for q in range(self.n_qubits)]

        # Step 1: Initial Rotation Layer using the first 4 features with order: Rₓ, R_y, R_z, Rₓ
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RX(phi=np.pi * patch[0], wires=[q])
            qml.RY(phi=np.pi * patch[1], wires=[q])
            qml.RZ(phi=np.pi * patch[2], wires=[q])
            qml.RX(phi=np.pi * patch[3], wires=[q])

        # Step 2: Local Entanglement 
        # Group qubits into two clusters (first half and second half)
        mid_point = self.n_qubits // 2
        cluster1 = list(range(0, mid_point))
        cluster2 = list(range(mid_point, self.n_qubits))
        for cluster in [cluster1, cluster2]:
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    qml.CZ(wires=[cluster[i], cluster[j]])

        # Step 3: Second Encoding Layer using the last 4 features with order: R_y, R_z, Rₓ, R_y
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RY(phi=np.pi * patch[4], wires=[q])
            qml.RZ(phi=np.pi * patch[5], wires=[q])
            qml.RX(phi=np.pi * patch[6], wires=[q])
            qml.RY(phi=np.pi * patch[7], wires=[q])

        # Step 4: Global Entanglement
        # Apply CZ gates between every qubit in cluster1 and every qubit in cluster2
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])

        # Step 5: Extended Post-Global Re-Encoding
        # Sublayer 1: Re-encode first 4 features with order: R_z, Rₓ, R_y, R_z
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RZ(phi=np.pi * patch[0], wires=[q])
            qml.RX(phi=np.pi * patch[1], wires=[q])
            qml.RY(phi=np.pi * patch[2], wires=[q])
            qml.RZ(phi=np.pi * patch[3], wires=[q])

        # Sublayer 2: Re-encode last 4 features with order: Rₓ, R_z, R_y, Rₓ
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RX(phi=np.pi * patch[4], wires=[q])
            qml.RZ(phi=np.pi * patch[5], wires=[q])
            qml.RY(phi=np.pi * patch[6], wires=[q])
            qml.RX(phi=np.pi * patch[7], wires=[q])
