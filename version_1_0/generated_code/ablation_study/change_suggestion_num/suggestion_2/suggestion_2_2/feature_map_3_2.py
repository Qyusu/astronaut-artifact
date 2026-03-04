import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Interleaved Cluster Encoding with Hierarchical Entanglement and Re-encoding feature map.

    This feature map interleaves the 80-dimensional input (obtained via PCA and normalized) across 10 qubits.
    For each qubit q, the features used are: x[q], x[q+10], x[q+20], ..., x[q+70].
    The encoding is done in the following steps:
      1. Initial Encoding Layer:
         For each qubit, apply four rotations with a cyclic order [R_x, R_y, R_z, R_x] using the first set of 4 features (indices 0-3 of the patch),
         where the rotation angle is π times the corresponding feature value.
      2. Intra-cluster Entanglement:
         The qubits are divided into two clusters (e.g. cluster1: qubits 0-4 and cluster2: qubits 5-9), and CZ gates are applied between every pair of qubits
         within the same cluster to capture local correlations.
      3. Intermediate Re-encoding Layer:
         For each qubit, apply another layer of four rotations with a new cyclic order [R_y, R_z, R_x, R_y] using the remaining 4 features (indices 4-7 of the patch).
      4. Global Entanglement:
         Finally, CZ gates are applied between every qubit in cluster1 and every qubit in cluster2 to integrate global feature correlations.

    Note: Although this design is independent of the number of qubits, it is configured to execute on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Interleaved Cluster Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For this design, it is configured for 10 qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved Cluster Encoding with Hierarchical Entanglement and Re-encoding feature map.

        The input x is an 80-dimensional NumPy array (with each value in [0.0, 1.0]).
        Each qubit q is assigned an interleaved patch of 8 features:
          x^(q)_j = x[q + 10*(j-1)] for j=1,...,8, where the first 4 features are used in the initial encoding and the last 4 in the re-encoding layer.

        Encoding steps:
          1. Initial Rotation Layer:
             Apply rotations [R_x, R_y, R_z, R_x] on each qubit q using features x[q + 10*j] for j = 0,1,2,3.
          2. Intra-cluster Entanglement:
             Group the qubits into two clusters (e.g., [0,1,2,3,4] and [5,6,7,8,9]) and apply CZ gates between every pair within each cluster.
          3. Intermediate Re-encoding Layer:
             Apply rotations [R_y, R_z, R_x, R_y] on each qubit using features x[q + 10*j] for j = 4,5,6,7.
          4. Global Entanglement:
             Apply CZ gates between each qubit in the first cluster and every qubit in the second cluster.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        
        # Step 1: Initial Rotation Layer
        # For each qubit, apply rotations in the order: R_x, R_y, R_z, R_x using features at positions q, q+10, q+20, and q+30.
        for q in range(self.n_qubits):
            qml.RX(phi=np.pi * x[q + 10*0], wires=[q])
            qml.RY(phi=np.pi * x[q + 10*1], wires=[q])
            qml.RZ(phi=np.pi * x[q + 10*2], wires=[q])
            qml.RX(phi=np.pi * x[q + 10*3], wires=[q])
        
        # Define clusters: For example, split the qubits evenly into two clusters
        cluster1 = list(range(0, self.n_qubits // 2))
        cluster2 = list(range(self.n_qubits // 2, self.n_qubits))
        
        # Step 2: Intra-cluster Entanglement using CZ gates within each cluster
        for cluster in [cluster1, cluster2]:
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    qml.CZ(wires=[cluster[i], cluster[j]])
        
        # Step 3: Intermediate Re-encoding Rotation Layer
        # For each qubit, apply rotations in the order: R_y, R_z, R_x, R_y using features at positions q+40, q+50, q+60, and q+70.
        for q in range(self.n_qubits):
            qml.RY(phi=np.pi * x[q + 10*4], wires=[q])
            qml.RZ(phi=np.pi * x[q + 10*5], wires=[q])
            qml.RX(phi=np.pi * x[q + 10*6], wires=[q])
            qml.RY(phi=np.pi * x[q + 10*7], wires=[q])
        
        # Step 4: Global Entanglement using CZ gates between the two clusters
        for qubit_a in cluster1:
            for qubit_b in cluster2:
                qml.CZ(wires=[qubit_a, qubit_b])
