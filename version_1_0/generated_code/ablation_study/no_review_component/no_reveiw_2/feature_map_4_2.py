import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class ClusteredModularTreeStructuredEntanglementFeatureMap(BaseFeatureMap):
    """Clustered Modular with Tree-Structured Entanglement feature map.

    This feature map encodes 80 classical features by dividing them into 10 blocks of 8 features.
    Each qubit in a 10-qubit system is responsible for encoding one block using an alternating
    sequence of Rz and Rx rotations. For each qubit, the j-th rotation (j = 1,...,8) is defined by:
      - Rz if j is odd
      - Rx if j is even
    with the rotation angle set to π times the corresponding feature value.

    After the local encoding, a global Hadamard layer is applied to all qubits to produce a
    uniform superposition. The qubits are then grouped into two clusters of five (first half and
    second half). Within each cluster, full entanglement is established via an all-to-all configuration
    of CZ gates. Finally, a bridging entanglement layer connects qubit 3 with qubit 8 and qubit 4 with
    qubit 9 to ensure robust global connectivity. This creates a tree-structured entanglement pattern
    that captures both local and global feature correlations for QSVM applications.

    Expected input:
      - x: A numpy array of shape (80,), with feature values normalized in [0.0, 1.0].

    Hyperparameters:
      n_qubits (int): Number of qubits in the circuit (default execution on a 10-qubit simulator).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Clustered Modular with Tree-Structured Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For a standard 10-qubit simulator, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Clustered Modular with Tree-Structured Entanglement feature map.

        Procedure:
          1. Verify the input x has the correct number of features (8 per qubit).
          2. For each qubit i, encode its block of 8 features [8*i, ..., 8*i+7] using alternating rotations:
             - For j in {0,...,7}, if (j+1) is odd, apply Rz with angle π*x[8*i+j]; if even, apply Rx.
          3. Apply a global Hadamard gate on every qubit to create a uniform superposition.
          4. Implement local entanglement:
             - Divide qubits into two clusters: cluster1 (first half) and cluster2 (second half).
             - Within each cluster, apply all-to-all CZ gates between every pair of qubits.
          5. Apply bridging entanglement by connecting qubit 3 with qubit 8 and qubit 4 with qubit 9 via CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits, ).
        """
        total_features: int = x.shape[0]
        required_features: int = 8 * self.n_qubits
        if total_features != required_features:
            raise ValueError(f"Expected input feature vector of length {required_features}, got {total_features}.")

        # ----------------------- Local Feature Encoding -----------------------
        # Each qubit encodes a block of 8 features using alternating Rz and Rx rotations.
        block_size: int = 8
        for qubit in range(self.n_qubits):
            block_start: int = qubit * block_size
            for j in range(block_size):
                angle: float = np.pi * x[block_start + j]
                # Use Rz for odd indices (j+1 odd) and Rx for even indices (j+1 even).
                if ((j + 1) % 2) == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # ----------------------- Global Hadamard Layer -----------------------
        # Apply Hadamard gate to every qubit to create a uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # ----------------------- Local Cluster Entanglement -----------------------
        # Divide qubits into two clusters of equal size (first half and second half).
        half: int = self.n_qubits // 2
        cluster1: list = list(range(half))
        cluster2: list = list(range(half, self.n_qubits))

        # Apply all-to-all CZ gates within cluster1
        for i in range(len(cluster1)):
            for j in range(i + 1, len(cluster1)):
                qml.CZ(wires=[cluster1[i], cluster1[j]])

        # Apply all-to-all CZ gates within cluster2
        for i in range(len(cluster2)):
            for j in range(i + 1, len(cluster2)):
                qml.CZ(wires=[cluster2[i], cluster2[j]])

        # ----------------------- Bridging Entanglement -----------------------
        # Connect qubit 3 with qubit 8 and qubit 4 with qubit 9 to enhance global connectivity.
        # Note: This is specifically designed for a 10-qubit system.
        qml.CZ(wires=[3, 8])
        qml.CZ(wires=[4, 9])
