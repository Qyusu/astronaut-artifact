import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Dual-Phase Patch Encoding with Clustered and Global Entanglement feature map.

    This feature map partitions an 80-dimensional input vector into 10 patches, each of 8 features, with each patch assigned to one qubit.
    The encoding proceeds as follows:
      1. Phase 1 - Initial Rotation Layer:
           For each qubit, the first 4 features of its patch are encoded using rotations in the order: R_x, R_y, R_z, R_x,
           with rotation angles set to π times the corresponding feature value.
      2. Intra-cluster Entanglement (Local):
           Qubits are grouped into two clusters (qubits 0-4 and qubits 5-9). Within each cluster, CZ gates are applied between every pair
           of qubits to capture local correlations.
      3. Phase 2 - Secondary Rotation Layer:
           For each qubit, the remaining 4 features of its patch are encoded using rotations in the order: R_z, R_x, R_y, R_z.
      4. Global Entanglement (Hierarchical):
           Finally, CZ gates are applied between qubits in different clusters to incorporate global correlations.

    This design is independent of the number of qubits; however, it will be executed on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Hierarchical Dual-Phase Patch Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for this design).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for Hierarchical Dual-Phase Patch Encoding with Clustered and Global Entanglement.

        The input x is an 80-dimensional vector (with each feature normalized to [0.0, 1.0]) partitioned into 10 patches. For each qubit (patch):
          - Phase 1: Encode the first 4 features using rotations in the order [R_x, R_y, R_z, R_x] with angles = π * feature.
          - Intra-cluster Entanglement: Group qubits into two clusters (qubits 0-4 and qubits 5-9) and apply CZ gates between every pair
            of qubits within the same cluster.
          - Phase 2: Encode the remaining 4 features using rotations in the order [R_z, R_x, R_y, R_z] with angles = π * feature.
          - Global Entanglement: Apply CZ gates between qubits across the two clusters to create global correlations.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        
        # Phase 1: Initial rotation layer for each qubit (using the first 4 features of each patch)
        for q in range(self.n_qubits):
            patch_start = q * 8
            qml.RX(phi=np.pi * x[patch_start + 0], wires=[q])
            qml.RY(phi=np.pi * x[patch_start + 1], wires=[q])
            qml.RZ(phi=np.pi * x[patch_start + 2], wires=[q])
            qml.RX(phi=np.pi * x[patch_start + 3], wires=[q])
        
        # Intra-cluster entanglement: Define clusters
        cluster1 = list(range(0, 5))   # Qubits 0,1,2,3,4
        cluster2 = list(range(5, 10))  # Qubits 5,6,7,8,9
        
        # Apply CZ gates within each cluster (local entanglement)
        for cluster in [cluster1, cluster2]:
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    qml.CZ(wires=[cluster[i], cluster[j]])
        
        # Phase 2: Secondary rotation layer for each qubit (using the last 4 features of each patch)
        for q in range(self.n_qubits):
            patch_start = q * 8
            qml.RZ(phi=np.pi * x[patch_start + 4], wires=[q])
            qml.RX(phi=np.pi * x[patch_start + 5], wires=[q])
            qml.RY(phi=np.pi * x[patch_start + 6], wires=[q])
            qml.RZ(phi=np.pi * x[patch_start + 7], wires=[q])
        
        # Global entanglement: Apply CZ gates between qubits from different clusters
        for q1 in cluster1:
            for q2 in cluster2:
                qml.CZ(wires=[q1, q2])
