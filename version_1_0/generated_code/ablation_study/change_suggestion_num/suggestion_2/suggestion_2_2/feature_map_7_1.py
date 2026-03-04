import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Blockwise Fixed-Order Encoding with 4-Feature Groups feature map.

    This feature map implements a blockwise encoding strategy for 80-dimensional data (processed via PCA), where
    each qubit is assigned an 8-feature patch. The patch is split into two blocks of 4 features each. In the first block,
    rotations are applied in the fixed order: R_x, R_y, R_z, R_x. Immediately afterward, a local entanglement layer
    (a ring of nearest-neighbor CZ gates) is applied to capture local correlations. In the second block, a second
    rotation order is used: R_y, R_z, R_x, R_y. Finally, a hierarchical global entanglement layer couples qubit clusters
    (using complete CZ connectivity between clusters) to integrate both local and global correlations.

    The overall circuit is given by:
        |Φ(x)⟩ = U_global [ ⨂_(q=1)^(n_qubits) ( (∏_(j=5)^8 R_(v_j)(π x^(q)_j)) U_local (∏_(j=1)^4 R_(u_j)(π x^(q)_j)) ) ] |0⟩^(⊗n_qubits)
    where for each qubit q, the first 4 features (indices 0-3) are encoded via rotations R_x, R_y, R_z, R_x and
    the next 4 features (indices 4-7) are encoded via rotations R_y, R_z, R_x, R_y.
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Blockwise Fixed-Order Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            permutation (np.ndarray, optional): A fixed permutation array of length 8*n_qubits to reorder the input features.
                Defaults to the identity permutation if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if permutation is None:
            # Default permutation: identity mapping of 0 to 8*n_qubits-1 (i.e., 80 features for 10 qubits)
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for Blockwise Fixed-Order Encoding with 4-Feature Groups.

        The circuit works as follows:
          1. Reorder the 80-dimensional input vector using the provided refined permutation.
          2. Partition the permuted input into 10 patches (one per qubit), each containing 8 features.
          3. For each qubit:
             a. Block 1: Apply rotations for features 0-3 using the fixed order: R_x, R_y, R_z, R_x with angles π*x.
          4. Apply a lightweight local entanglement layer using a ring of nearest-neighbor CZ gates across all qubits.
          5. For each qubit:
             a. Block 2: Apply rotations for features 4-7 using the fixed order: R_y, R_z, R_x, R_y with angles π*x.
          6. Apply a hierarchical global entanglement layer by splitting qubits into two clusters and applying complete
             CZ connectivity between the clusters.

        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        # Step 1: Reorder the input features using the refined permutation
        x_permuted = x[self.permutation]

        # Step 2: Partition the input into patches; each qubit gets 8 features
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Step 3: For each qubit, apply Block 1 rotations on features 0-3
        # Block 1 rotation order: (R_x, R_y, R_z, R_x)
        block1_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX]
        for q in range(self.n_qubits):
            for i, rotation_gate in enumerate(block1_sequence):
                angle = np.pi * patches[q][i]
                rotation_gate(phi=angle, wires=[q])

        # Step 4: Apply a lightweight local entanglement layer with a ring of nearest-neighbor CZ gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 5: For each qubit, apply Block 2 rotations on features 4-7
        # Block 2 rotation order: (R_y, R_z, R_x, R_y)
        block2_sequence = [qml.RY, qml.RZ, qml.RX, qml.RY]
        for q in range(self.n_qubits):
            for j, rotation_gate in enumerate(block2_sequence):
                angle = np.pi * patches[q][4 + j]
                rotation_gate(phi=angle, wires=[q])

        # Step 6: Apply the hierarchical global entanglement layer
        # Split the qubits into two clusters (e.g., first half and second half) and connect them completely via CZ gates.
        mid = self.n_qubits // 2
        cluster1 = list(range(mid))
        cluster2 = list(range(mid, self.n_qubits))
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])
