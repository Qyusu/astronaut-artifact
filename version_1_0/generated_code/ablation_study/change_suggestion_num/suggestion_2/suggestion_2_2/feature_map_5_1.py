import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Multi-Block Alternating Encoding with Correlation-Enhanced Permutation feature map.

    This feature map implements a layered encoding strategy for an 80-dimensional input vector (obtained via PCA and correlation-based reordering),
    where each of n qubits is assigned an 8-feature patch. In the current design, the circuit is organized into alternating blocks as follows:
      1. Block 1:
         - Each qubit is rotated with the first 4 features using fixed, non-trainable rotations in the order: Rₓ, R_y, R_z, Rₓ,
           with angles given by π times the feature values.
         - A local entanglement layer (U_{local,1}) is applied, entangling qubits within clusters (e.g., via complete intra-cluster CZ connections).
      2. Block 2:
         - Each qubit is rotated with the remaining 4 features using rotations in the order: R_y, R_z, Rₓ, R_y.
         - A second local entanglement layer (U_{local,2}) is applied using the same clustering strategy.
      3. Global Entanglement:
         - A hierarchical global entanglement (U_{global}) couples qubits across clusters by applying CZ gates between every qubit in one cluster and every qubit in the other.
      4. Post-Global Re-Encoding:
         - A final re-encoding layer (U_{post}) acts on all 8 features per qubit using a cyclic order: R_z, Rₓ, R_y, R_z, Rₓ, R_y, R_z, Rₓ.

    Each rotation is implemented with an angle of π multiplied by the corresponding, pre-permuted feature value. The fixed permutation
    (which combines PCA variance ranking and pairwise feature correlation) is provided as an optional argument in the constructor,
    defaulting to the identity permutation if not specified. Although the design is agnostic to the number of qubits, it is intended to be
    executed on a 10-qubit simulator (with input dimension 80).
    """
    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Multi-Block Alternating Encoding with Correlation-Enhanced Permutation feature map.

        Args:
            n_qubits (int): Number of qubits. The input dimension must equal 8 * n_qubits (e.g., 80 for 10 qubits).
            permutation (np.ndarray, optional): A fixed permutation array of length 8 * n_qubits for reordering the input data.
                If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if permutation is None:
            # Default permutation: identity (no reordering)
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Multi-Block Alternating Encoding with Correlation-Enhanced Permutation feature map.

        The sequence of operations is as follows:
          1. Reorder the input vector x using the fixed permutation so that each qubit q obtains an 8-feature patch:
             patch^(q) = [ x_permuted[q + n_qubits * j] for j in range(8) ].
          2. Block 1:
             a. Apply rotations on the first 4 features per qubit in the order: Rₓ, R_y, R_z, Rₓ.
             b. Apply a local entanglement layer (U_{local,1}) via complete intra-cluster CZ gates.
          3. Block 2:
             a. Apply rotations on the last 4 features per qubit in the order: R_y, R_z, Rₓ, R_y.
             b. Apply a second local entanglement layer (U_{local,2}) via complete intra-cluster CZ gates.
          4. Global Entanglement:
             Apply CZ gates between qubits in different clusters (e.g., first half and second half).
          5. Post-Global Re-Encoding:
             Apply a final re-encoding rotation layer on each qubit using all 8 features with the order:
             R_z, Rₓ, R_y, R_z, Rₓ, R_y, R_z, Rₓ.

        Each rotation uses an angle of π multiplied by the corresponding feature value.

        Args:
            x (np.ndarray): Input data of shape (8 * n_qubits,), expected to be (80,) for 10 qubits.
        """
        
        # Step 0: Reorder the input data using the fixed permutation
        x_permuted = x[self.permutation]

        # Divide the input into patches: each qubit receives an 8-feature patch
        patches = [x_permuted[q::self.n_qubits] for q in range(self.n_qubits)]
        
        # Define clusters for local entanglement (e.g., first half and second half of the qubits)
        mid_point = self.n_qubits // 2
        cluster1 = list(range(0, mid_point))
        cluster2 = list(range(mid_point, self.n_qubits))

        # Block 1: Encode the first 4 features per qubit using the order: Rₓ, R_y, R_z, Rₓ
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RX(phi=np.pi * patch[0], wires=[q])
            qml.RY(phi=np.pi * patch[1], wires=[q])
            qml.RZ(phi=np.pi * patch[2], wires=[q])
            qml.RX(phi=np.pi * patch[3], wires=[q])

        # U_local,1: Local entanglement block (intra-cluster CZ gates) after Block 1
        for cluster in [cluster1, cluster2]:
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    qml.CZ(wires=[cluster[i], cluster[j]])

        # Block 2: Encode the last 4 features per qubit using the order: R_y, R_z, Rₓ, R_y
        for q in range(self.n_qubits):
            patch = patches[q]
            qml.RY(phi=np.pi * patch[4], wires=[q])
            qml.RZ(phi=np.pi * patch[5], wires=[q])
            qml.RX(phi=np.pi * patch[6], wires=[q])
            qml.RY(phi=np.pi * patch[7], wires=[q])

        # U_local,2: Second local entanglement block (intra-cluster CZ gates) after Block 2
        for cluster in [cluster1, cluster2]:
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    qml.CZ(wires=[cluster[i], cluster[j]])

        # U_global: Hierarchical global entanglement coupling clusters via CZ gates
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])
                
        # U_post: Post-global re-encoding layer using all 8 features in the order:
        # R_z, Rₓ, R_y, R_z, Rₓ, R_y, R_z, Rₓ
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
