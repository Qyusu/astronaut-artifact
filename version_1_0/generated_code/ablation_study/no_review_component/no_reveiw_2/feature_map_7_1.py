import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedClusteredModularMidEntanglementHadamardBoostFeatureMap(BaseFeatureMap):
    """
    Enhanced Clustered Modular with Mid-Entanglement Hadamard Boost feature map.

    This feature map takes an 80-dimensional PCA-reduced input and divides it into 10 blocks of 8 features,
    where each block is assigned to a distinct qubit in a 10-qubit system. Each block is encoded using an
    alternating sequence of rotations: Rz is applied for odd-indexed features and Rx for even-indexed ones (when
    considering 1-indexed positions, i.e. the 1st, 3rd, 5th, and 7th features use Rz while the 2nd, 4th, 6th,
    and 8th use Rx). Each rotation angle is given by π times the corresponding feature value.

    After the encoding stage, the circuit applies a series of Hadamard and entanglement operations:
      1. A global Hadamard layer (H^(⊗10)) is applied to all qubits, creating a uniform superposition.
      2. The qubits are then partitioned into two clusters:
           - Cluster A: qubits 1–5 (wires 0–4 in 0-indexed notation)
           - Cluster B: qubits 6–10 (wires 5–9 in 0-indexed notation)
         Within each cluster, full intra-cluster entanglement is established via CZ gates applied to every pair of qubits.
      3. A mid-layer Hadamard transformation is applied to all qubits to re-mix the amplitudes.
      4. A bipartite bridge of CZ gates is then applied between every qubit in Cluster A and every qubit in Cluster B.
      5. Finally, a terminal global Hadamard layer is applied to yield the final quantum state.

    The overall circuit is described by the formula:

        |Φ(x)⟩ = H_final · U_bridge · H_mid · (U_clusterA ⊗ U_clusterB) · H_init · ⨂_{i=1}^{10} [∏_{j=1}^{8} R_{a(j)}(π x_{8(i-1)+j})] |0⟩^(⊗10),

    where U_clusterA = ∏_{i<j, i,j ∈ {1,...,5}} CZ(i,j),
          U_clusterB = ∏_{i<j, i,j ∈ {6,...,10}} CZ(i,j),
          U_bridge = ∏_{i=1}^{5}∏_{j=6}^{10} CZ(i,j), and
          a(j) = Rz if j is odd, Rx if j is even (with j being the 1-indexed feature position within each block).

    Note: The input feature vector x must have a length of 8 * n_qubits. For a 10-qubit simulator, x should have 80 elements.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Enhanced Clustered Modular feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, use n_qubits = 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Clustered Modular with Mid-Entanglement Hadamard Boost feature map.

        The circuit performs the following steps:
          1. Validate that the input vector has length 8 * n_qubits.
          2. For each qubit i, encode a block of 8 features using an alternating rotation sequence:
             - For the j-th feature in the block (j = 1,...,8):
                 if j is odd (i.e. j=1,3,5,7): apply Rz with angle π * feature_value,
                 if j is even (i.e. j=2,4,6,8): apply Rx with angle π * feature_value.
          3. Apply an initial global Hadamard layer (H^(⊗10)) on all qubits.
          4. Partition qubits into two clusters and apply intra-cluster entanglement:
             - Cluster A: qubits 0 to 4; Cluster B: qubits 5 to 9
             - For each cluster, apply CZ gates between every pair of qubits.
          5. Apply a mid-layer Hadamard transformation on all qubits.
          6. Apply a bipartite bridge of CZ gates between every qubit in Cluster A and every qubit in Cluster B.
          7. Conclude with a final global Hadamard layer on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,).
        """
        total_features: int = x.shape[0]
        expected_features: int = 8 * self.n_qubits
        if total_features != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, got {total_features}.")

        # Step 1: Encoding each qubit with a block of 8 features
        # For qubit i, the corresponding block is x[8*i : 8*(i+1)]
        for i in range(self.n_qubits):
            block_start: int = i * 8
            block_end: int = block_start + 8
            block: np.ndarray = x[block_start:block_end]
            
            # Encode the block using alternating rotations
            # For j (0-indexed), if (j+1) is odd, use RZ; if (j+1) is even, use RX
            for j, feature in enumerate(block):
                angle: float = np.pi * feature
                if (j + 1) % 2 == 1:  # j+1 is odd -> use RZ
                    qml.RZ(phi=angle, wires=[i])
                else:  # j+1 is even -> use RX
                    qml.RX(phi=angle, wires=[i])

        # Step 2: Apply initial global Hadamard (H_init) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 3: Apply intra-cluster entanglement
        # Define clusters. In 0-indexed notation: Cluster A: qubits 0-4, Cluster B: qubits 5-9
        cluster_a = list(range(0, 5))
        cluster_b = list(range(5, self.n_qubits))

        # Intra-cluster entanglement for Cluster A
        for idx, qubit_i in enumerate(cluster_a):
            for qubit_j in cluster_a[idx + 1:]:
                qml.CZ(wires=[qubit_i, qubit_j])

        # Intra-cluster entanglement for Cluster B
        for idx, qubit_i in enumerate(cluster_b):
            for qubit_j in cluster_b[idx + 1:]:
                qml.CZ(wires=[qubit_i, qubit_j])

        # Step 4: Apply mid-layer Hadamard (H_mid) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 5: Apply bipartite bridge entanglement (U_bridge)
        for qubit_a in cluster_a:
            for qubit_b in cluster_b:
                qml.CZ(wires=[qubit_a, qubit_b])

        # Step 6: Apply final global Hadamard (H_final) on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
