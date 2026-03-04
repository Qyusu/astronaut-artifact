import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SelectiveClusteredEntanglementWithAlternatingRotations(BaseFeatureMap):
    """Selective Clustered Entanglement with Alternating Rotations feature map.

    This feature map encodes an 80-dimensional PCA-transformed input into a quantum state by dividing the input equally
    among 10 qubits (each receiving 8 features). For each qubit, an 8-step rotation sequence is applied where the rotations
    alternate between R_Y and R_Z. Each rotation angle is computed as the product of a fixed scaling factor, alpha, and the
    corresponding input feature.

    After the local encoding, the entanglement phase is executed in two stages:
      1. Within each of two clusters (cluster 1: qubits 0-4, cluster 2: qubits 5-9), a ring entanglement is applied via
         nearest-neighbor CNOT gates.
      2. A selective bridging entanglement (U_bridge) is then applied by connecting specific qubits from the two clusters.
         By default, the bridging connection links qubit 2 (third qubit in cluster 1) with qubit 7 (third qubit in cluster 2),
         effectively integrating local correlations into a globally coherent state.

    The overall state preparation is given by:
      |Φ(x)⟩ = U_bridge ( U_ring^(1) ⊗ U_ring^(2) ) [ ⊗_{j=1}^{10} ∏_{k=1}^{8} R_{θ_{j,k}}(α · x_{8(j-1)+k}) ] |0⟩^(⊗10),
    where for each qubit j and rotation step k, the rotation type is R_Y if k is odd and R_Z if k is even.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        alpha (float): Uniform scaling factor for each rotation angle (default is 1.0).
        bridge_connections (list[tuple[int, int]]): List of qubit pairs for bridging entanglement between clusters.
            By default, it is set to [(2, 7)], connecting qubit 2 from the first cluster to qubit 7 from the second cluster.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, bridge_connections: list = None) -> None:
        """Initialize the Selective Clustered Entanglement with Alternating Rotations feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha (float): Scaling factor for computing rotation angles. Default is 1.0.
            bridge_connections (list[tuple[int, int]], optional): List of qubit pairs for bridging entanglement.
                If None, a default connection [(2, 7)] is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.features_per_qubit: int = 8  # Since 80 features are evenly distributed among 10 qubits
        
        # Set default bridging connection if not provided
        if bridge_connections is None:
            # Default: connect qubit 2 (third qubit of cluster 1: indices 0-4) with qubit 7 (third qubit of cluster 2: indices 5-9)
            self.bridge_connections = [(2, 7)]
        else:
            self.bridge_connections = bridge_connections

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective Clustered Entanglement with Alternating Rotations feature map.
        
        The circuit consists of two main stages:
          1. Local encoding: The 80-dimensional input is split into 10 blocks. For each qubit, an 8-step rotation
             sequence is applied, alternating between R_Y and R_Z gates. The rotation angles are computed as
             alpha multiplied by the respective input feature.
          2. Entanglement stage:
             a. Ring entanglement: Within each cluster (qubits 0-4 and qubits 5-9), a ring of CNOT gates is applied
                to entangle nearest neighbors.
             b. Bridging entanglement: Specific bridging CNOT connections (as defined in self.bridge_connections) are
                applied to connect the two clusters.
        
        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Stage 1: Local encoding using alternating rotations
        for j in range(self.n_qubits):
            block_start = j * self.features_per_qubit
            for k in range(self.features_per_qubit):
                angle = self.alpha * x[block_start + k]
                # For k (1-indexed): odd -> R_Y, even -> R_Z
                if (k + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])
        
        # Stage 2: Entanglement
        # Define clusters: first half and second half
        cluster1 = list(range(0, self.n_qubits // 2))
        cluster2 = list(range(self.n_qubits // 2, self.n_qubits))
        
        # a. Ring entanglement within each cluster
        for cluster in [cluster1, cluster2]:
            n_cluster = len(cluster)
            for i in range(n_cluster):
                control = cluster[i]
                target = cluster[(i + 1) % n_cluster]  # Wrap-around for ring connectivity
                qml.CNOT(wires=[control, target])
        
        # b. Bridging entanglement between clusters
        for connection in self.bridge_connections:
            # Each connection is a tuple (q1, q2) where q1 is from cluster1 and q2 is from cluster2
            qml.CNOT(wires=list(connection))
