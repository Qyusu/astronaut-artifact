import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ClusteredModularDualBridgeSerialRingEntanglementFeatureMap(BaseFeatureMap):
    """
    Clustered Modular with Dual-Bridge and Serial Ring Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state on n_qubits qubits.
    The encoding is performed by splitting the 80 features into 10 blocks (one block per qubit), each of
    8 features. Within each block, the features are encoded using a fixed sequence of single-qubit rotations:
      - For odd-indexed features (j = 1, 3, 5, 7 in one-indexing), apply R_z(π * feature_value).
      - For even-indexed features (j = 2, 4, 6, 8 in one-indexing), apply R_x(π * feature_value).

    After the data encoding, a series of entanglement layers are applied:
      1. H_init (Preliminary global Hadamard) on all qubits to create a uniform superposition.
      2. U_cluster: The qubits are divided into two clusters (first half and second half) and are fully
         entangled within each cluster using all-to-all Controlled-Z (CZ) gates.
      3. U_bridge: A dual bridging layer applies CZ gates between selected qubits across the two clusters.
         In a 10-qubit setting, CZ is applied between qubit 2 and qubit 7, and between qubit 4 and qubit 9
         (in one-indexed notation), which corresponds to wires [1, 6] and [3, 8] in 0-indexing.
      4. U_ring: A serial ring entanglement layer that applies CZ gates between each qubit and its neighbor in
         a cyclic order (i.e., qubit i and qubit (i+1) mod n_qubits).
      5. H_final: A terminal global Hadamard layer is applied to all qubits to yield the final state.

    The overall circuit is given by:

      |Φ(x)⟩ = H_final · U_ring · U_bridge · (U_clusterA ⊗ U_clusterB) · H_init · \(\bigotimes_{i=1}^{10} \prod_{j=1}^{8} R_c(π x_{8(i-1)+j})\) |0⟩^(\otimes 10),

    where
      U_clusterA = \(\prod_{i<j,\, i,j \in {1,...,5}} CZ(i,j)\),
      U_clusterB = \(\prod_{i<j,\, i,j \in {6,...,10}} CZ(i,j)\),
      U_bridge   = CZ(2,7) · CZ(4,9)  [in one-indexed notation], and
      R_c(·)    = { R_z(·) if j is odd, R_x(·) if j is even }.

    Note: The input vector x must have length 8 * n_qubits (which is typically 80 for a 10-qubit system).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the feature map with the specified number of qubits.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional feature vector, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit performs the following steps:
          1. Validate the input dimension. Expecting 8 * n_qubits features.
          2. For each qubit, encode its dedicated block of 8 features using:
                - R_z for features at odd positions (1st, 3rd, 5th, 7th),
                - R_x for features at even positions (2nd, 4th, 6th, 8th),
             with the rotation angle set to π * feature_value.
          3. Apply the preliminary global Hadamard layer (H_init) on all qubits.
          4. Entangle qubits within each cluster:
                - Cluster A: qubits from 0 to (n_qubits/2 - 1), full all-to-all CZ connectivity.
                - Cluster B: qubits from n_qubits/2 to n_qubits - 1, full all-to-all CZ connectivity.
          5. Apply the dual bridging layer with CZ gates between selected qubits across clusters.
             For a 10-qubit system, this applies CZ between wires [1, 6] and [3, 8].
          6. Apply a serial ring entanglement layer connecting each qubit with its cyclic neighbor.
          7. Apply the terminal global Hadamard layer (H_final) on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {x.shape[0]}.")

        # Step 1: Encode data on each qubit
        # Each qubit i gets a block of 8 features: x[8*i:8*i+8]
        for q in range(self.n_qubits):
            block = x[8 * q : 8 * q + 8]
            # For each feature in the block, apply rotation:
            # If position (j+1) is odd -> use R_z, if even -> use R_x.
            for j, feature in enumerate(block):
                angle: float = np.pi * feature
                if (j + 1) % 2 != 0:
                    # j+1 is odd
                    qml.RZ(phi=angle, wires=[q])
                else:
                    # j+1 is even
                    qml.RX(phi=angle, wires=[q])

        # Step 2: Apply preliminary global Hadamard (H_init) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 3: Entangle qubits within clusters
        # Define clusters: Cluster A (first half) and Cluster B (second half)
        half: int = self.n_qubits // 2
        cluster_A = list(range(0, half))
        cluster_B = list(range(half, self.n_qubits))

        # Entangle Cluster A with all-to-all CZ gates
        for i in range(len(cluster_A)):
            for j in range(i + 1, len(cluster_A)):
                qml.CZ(wires=[cluster_A[i], cluster_A[j]])

        # Entangle Cluster B with all-to-all CZ gates
        for i in range(len(cluster_B)):
            for j in range(i + 1, len(cluster_B)):
                qml.CZ(wires=[cluster_B[i], cluster_B[j]])

        # Step 4: Apply dual bridging layer between clusters
        # For a 10-qubit system, bridge qubit 2 with qubit 7 and qubit 4 with qubit 9 (in one-indexed notation),
        # which corresponds to wires [1, 6] and [3, 8] in 0-indexing.
        if len(cluster_A) >= 2 and len(cluster_B) >= 2:
            qml.CZ(wires=[cluster_A[1], cluster_B[1]])
        if len(cluster_A) >= 4 and len(cluster_B) >= 4:
            qml.CZ(wires=[cluster_A[3], cluster_B[3]])

        # Step 5: Apply serial ring entanglement (U_ring): connect each qubit with its neighbor in a cyclic manner
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Step 6: Apply terminal global Hadamard (H_final) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
