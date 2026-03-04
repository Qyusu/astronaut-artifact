import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Individual Feature Encoding with Interleaved Lightweight Entanglement feature map.

    This feature map reorders an 80-dimensional PCA-reduced input using a refined fixed permutation that considers
    both PCA ranking and feature correlation. Each qubit is assigned an 8-feature patch. Then, each feature in the
    patch is individually encoded by applying a rotation gate with an angle proportional to π multiplied by the feature
    value. The rotation axis follows the fixed sequence:
        (R_x, R_y, R_z, R_x, R_z, R_y, R_x, R_z).

    After each single-feature rotation across all qubits, a lightweight local entanglement layer is applied via a ring
    of nearest-neighbor CZ gates. Finally, a hierarchical global entanglement layer couples clusters of qubits using
    complete CZ connectivity to integrate the locally encoded information into a unified quantum state.

    Note: Although the design is independent of the number of qubits, this implementation targets a 10-qubit simulator
    for an 80-dimensional input vector.
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Hierarchical Individual Feature Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            permutation (np.ndarray, optional): A fixed permutation array of length 8*n_qubits to reorder the input features.
                Defaults to the identity permutation if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if permutation is None:
            # Default permutation: identity mapping of 0 to 8*n_qubits-1
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for Hierarchical Individual Feature Encoding with Interleaved Lightweight Entanglement.

        The circuit performs the following steps:
          1. Reorder the 80-dimensional input using the provided refined permutation.
          2. Partition the permuted input into 10 patches (each of 8 features, one patch per qubit).
          3. For each of the 8 features:
             a. For every qubit, apply a rotation gate with angle π * (feature value) using an axis selected from the fixed
                sequence: [R_x, R_y, R_z, R_x, R_z, R_y, R_x, R_z].
             b. After encoding the feature across all qubits, apply a local entanglement layer using CZ gates in a ring
                topology (nearest-neighbor connectivity).
          4. Apply a hierarchical global entanglement layer by splitting the qubits into two clusters and applying complete
             CZ connectivity between every qubit in one cluster with every qubit in the other.

        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        
        # Step 1: Reorder input features using the refined permutation
        x_permuted = x[self.permutation]

        # Step 2: Partition the input into patches (each patch has 8 features per qubit)
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # Define the fixed rotation sequence for each feature in the patch
        # Sequence: (R_x, R_y, R_z, R_x, R_z, R_y, R_x, R_z)
        rotation_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RZ, qml.RY, qml.RX, qml.RZ]

        # Step 3: Sequentially encode each feature with interleaved local entanglement
        for feature_idx in range(8):
            # Apply individual rotation for current feature on each qubit
            for qubit in range(self.n_qubits):
                feature_value = patches[qubit][feature_idx]
                gate = rotation_sequence[feature_idx]
                # Apply the rotation gate with angle π * feature_value
                gate(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply a local entanglement layer using a ring topology with nearest-neighbor CZ gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
        
        # Step 4: Hierarchical global entanglement layer
        # Split qubits into two clusters (e.g., first half and second half)
        mid = self.n_qubits // 2
        cluster1 = list(range(mid))
        cluster2 = list(range(mid, self.n_qubits))
        # Apply complete CZ connectivity between the two clusters
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])
