import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Cascaded Alternating Blocks with Embedded Re-Encoding and Refined Permutation feature map.

    This feature map implements a cascaded encoding strategy for an 80-dimensional input vector (obtained via PCA and
    correlation-based refined permutation), where each qubit is assigned an 8-feature patch. The patch is encoded in four
    cascaded sub-blocks. In each sub-block two features are encoded using fixed rotations followed by a local entanglement
    layer (implemented as a ring of CZ gates). The sub-blocks are defined as follows:

      Sub-block 1:
        - Features 1-2 are encoded using rotations in the order: R_x, R_y.
        - Followed by a local entanglement layer (nearest-neighbor/ring entanglement).

      Sub-block 2:
        - Features 3-4 are encoded using rotations in the order: R_z, R_x.
        - Followed by a local entanglement layer.

      Sub-block 3:
        - Features 5-6 are encoded using rotations in the order: R_y, R_z.
        - Followed by a local entanglement layer.

      Sub-block 4:
        - Features 7-8 are encoded using rotations in the order: R_x, R_y.
        - Followed by a local entanglement layer.

    After these cascaded blocks, a global entanglement layer couples qubits across clusters (first half and second half),
    and finally a post-global re-encoding layer applies a cyclic rotation over the entire 8-feature patch in the order
    R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x.

    Each rotation uses an angle of π multiplied by the corresponding (normalized) feature value.
    Although the design is independent of the number of qubits, the implementation is intended to be executed on a
    10-qubit simulator (with input dimension 80).
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Cascaded Alternating Blocks with Embedded Re-Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For example, 10 qubits require an 80-dimensional input.
            permutation (np.ndarray, optional): A fixed refined permutation array of length 8 * n_qubits for reordering
                the input data. Defaults to the identity permutation if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if permutation is None:
            # Default permutation is the identity: no reordering
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cascaded Alternating Blocks with Embedded Re-Encoding feature map.

        The circuit is constructed as follows:
          1. The input vector x (of shape (8*n_qubits,)) is re-ordered using a fixed refined permutation.
          2. The permuted vector is split into patches so that each qubit q receives an 8-feature patch:
                patch^(q) = x_permuted[8*q : 8*q+8].
          3. The patch of each qubit is processed in 4 cascaded sub-blocks:
             - Sub-block 1: Apply rotations R_x and R_y using features 1 and 2, respectively,
               then apply a local entanglement layer (ring entanglement via CZ gates).
             - Sub-block 2: Apply rotations R_z and R_x using features 3 and 4,
               then a local entanglement layer is applied.
             - Sub-block 3: Apply rotations R_y and R_z using features 5 and 6,
               then a local entanglement layer is applied.
             - Sub-block 4: Apply rotations R_x and R_y using features 7 and 8,
               then a local entanglement layer is applied.
          4. A global entanglement layer couples qubits across clusters (first half vs second half) using CZ gates.
          5. A post-global re-encoding layer re-applies rotations on the entire patch with the cyclic order:
             R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x.

        Each rotation uses an angle of π multiplied by the corresponding input feature value.

        Args:
            x (np.ndarray): Input data of shape (8 * n_qubits,), e.g., (80,) for 10 qubits.
        """
        
        # Step 1: Apply the refined permutation to reorder the input features
        x_permuted = x[self.permutation]

        # Step 2: Split the permuted input into contiguous patches of 8 features per qubit
        patches = [x_permuted[8 * q : 8 * q + 8] for q in range(self.n_qubits)]

        # Define the rotation orders for each of the 4 cascaded sub-blocks:
        # Each tuple corresponds to (first rotation, second rotation) for the sub-block
        subblock_rotations = [ (qml.RX, qml.RY),  # Sub-block 1: features 1 & 2
                               (qml.RZ, qml.RX),  # Sub-block 2: features 3 & 4
                               (qml.RY, qml.RZ),  # Sub-block 3: features 5 & 6
                               (qml.RX, qml.RY)   # Sub-block 4: features 7 & 8
                             ]

        # Process each cascaded sub-block
        for k, (rot1, rot2) in enumerate(subblock_rotations):
            feature_idx1 = 2 * k      # first feature index for the sub-block
            feature_idx2 = 2 * k + 1  # second feature index for the sub-block
            
            # For each qubit, apply the two rotations using the designated features
            for q in range(self.n_qubits):
                patch = patches[q]
                # First rotation in the sub-block
                rot1(phi=np.pi * patch[feature_idx1], wires=[q])
                # Second rotation in the sub-block
                rot2(phi=np.pi * patch[feature_idx2], wires=[q])
            
            # U_local^(k): Apply a local entanglement layer using ring entanglement (nearest-neighbor CZ gates)
            for q in range(self.n_qubits):
                next_qubit = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_qubit])

        # Global entanglement: Couple qubits across clusters (first half vs second half)
        mid_point = self.n_qubits // 2
        cluster1 = list(range(0, mid_point))
        cluster2 = list(range(mid_point, self.n_qubits))
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])

        # Post-global re-encoding: Re-apply rotations over the entire patch using the cyclic order
        # The order used is: R_z, R_x, R_y, R_z, R_x, R_y, R_z, R_x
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
