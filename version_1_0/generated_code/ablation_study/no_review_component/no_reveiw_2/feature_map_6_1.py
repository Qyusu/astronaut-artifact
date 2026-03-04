import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedClusteredModularExtendedBipartiteBridgeEntanglementFeatureMap(BaseFeatureMap):
    """
    Enhanced Clustered Modular with Extended Bipartite Bridge Entanglement feature map.

    This feature map partitions the 80-dimensional input into 10 blocks of 8 features,
    where each block is encoded on a separate qubit (for a 10-qubit system).
    The encoding uses a fixed sequence of non-trainable rotations that alternate between Rz and Rx:
      - For each block (corresponding to qubit i), the j-th rotation (j = 1,...,8) is applied with an angle
        equal to λ * π * x_{8*i+j}.
      - The rotation axis is Rz if j is odd and Rx if j is even.

    After encoding, a global Hadamard layer is applied over all qubits to create a uniform superposition.
    The qubits are then segmented into two clusters:
         - Cluster A: qubits 1–5 (0-indexed: 0–4)
         - Cluster B: qubits 6–10 (0-indexed: 5–9)
    Complete intra-cluster entanglement is performed in each cluster via all-to-all CZ gates,
    followed by an extended bipartite bridge that entangles every qubit in Cluster A with every qubit in Cluster B.

    The circuit is defined as:
      |Φ(x)⟩ = U_bridge (U_clusterA ⊗ U_clusterB) [ H^(⊗n) ⨂_(i=1)^(n) ∏_(j=1)^(8) R_{axis(j)}(λπ x_{8(i-1)+j}) ] |0⟩^(⊗n)
    where n is the number of qubits.

    Hyperparameter:
      scaling (λ): a fixed scaling parameter applied to the rotation angles (default is 1.0).

    Note: While the design is modular, the input vector must have a length equal to 8 * n_qubits.
    """

    def __init__(self, n_qubits: int, scaling: float = 1.0) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits, e.g., 10 for an 80-dimensional input.
            scaling (float, optional): Scaling parameter λ for rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Clustered Modular with Extended Bipartite Bridge Entanglement feature map.

        The circuit consists of the following steps:
          1. Verify that the input vector x has length equal to 8 * n_qubits.
          2. For each qubit, encode a block of 8 features using alternating rotations (Rz on odd-indexed features and Rx on even-indexed).
             The rotation angle is computed as (scaling * π * feature_value).
          3. Apply a global Hadamard gate on all qubits to create a uniform superposition.
          4. Perform intra-cluster entanglement:
               - Cluster A: all-to-all CZ gates among qubits 0 to (n_qubits/2 - 1), typically qubits 0-4.
               - Cluster B: all-to-all CZ gates among qubits n_qubits/2 to n_qubits-1, typically qubits 5-9.
          5. Implement an extended bipartite bridge by applying CZ gates between every qubit in Cluster A and every qubit in Cluster B.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        total_features: int = x.shape[0]
        expected_features: int = 8 * self.n_qubits
        if total_features != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {total_features}.")

        # Step 1: Encode each block of 8 features onto each qubit
        for qubit in range(self.n_qubits):
            # Extract the block of 8 features corresponding to the current qubit
            start_index: int = qubit * 8
            end_index: int = start_index + 8
            block_features: np.ndarray = x[start_index:end_index]

            # Apply the sequence of rotations on the qubit
            # For j = 1,...,8 : use Rz if j is odd, Rx if j is even (1-indexed)
            # In 0-indexing: if index % 2 == 0 => Rz, else Rx
            for idx, feature in enumerate(block_features):
                angle: float = self.scaling * np.pi * feature
                if idx % 2 == 0:
                    # idx 0,2,4,6 correspond to j=1,3,5,7: apply Rz
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # idx 1,3,5,7 correspond to j=2,4,6,8: apply Rx
                    qml.RX(phi=angle, wires=[qubit])

        # Step 2: Apply a global Hadamard layer on all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 3: Define clusters
        # For a 10-qubit system, cluster A: qubits 0-4, cluster B: qubits 5-9.
        # For general n_qubits, we split into two equal clusters.
        half: int = self.n_qubits // 2
        cluster_A = list(range(half))
        cluster_B = list(range(half, self.n_qubits))

        # Step 4: Intra-cluster entanglement
        # Cluster A entanglement: apply CZ gates among all unique pairs within cluster A
        for i in range(len(cluster_A)):
            for j in range(i + 1, len(cluster_A)):
                qml.CZ(wires=[cluster_A[i], cluster_A[j]])

        # Cluster B entanglement: apply CZ gates among all unique pairs within cluster B
        for i in range(len(cluster_B)):
            for j in range(i + 1, len(cluster_B)):
                qml.CZ(wires=[cluster_B[i], cluster_B[j]])

        # Step 5: Extended bipartite bridge entanglement
        # Apply CZ gates between every qubit in cluster A and every qubit in cluster B
        for a in cluster_A:
            for b in cluster_B:
                qml.CZ(wires=[a, b])
