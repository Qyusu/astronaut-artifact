import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """Cyclic Distributed Clustered Entangled Feature Map.

    In this design, each of the 80 PCA-reduced features is assigned to a qubit using a modulo operation to
    ensure a round-robin distribution. For feature i, the corresponding rotation angle is defined as:
        θᵢ = π * xᵢ
    and the rotation axis is chosen according to a fixed cycle:
        if (i mod 3 == 0): use Rz
        if (i mod 3 == 1): use Rx
        if (i mod 3 == 2): use Ry

    After encoding the features via these rotations, the qubits are partitioned into two clusters. For a
    10-qubit simulator, the two clusters are defined as Cluster 1: qubits 0–4 and Cluster 2: qubits 5–9.
    Within each cluster, full intra-cluster entanglement is achieved by applying pairwise CNOT gates between
    every pair of qubits (with the lower-indexed qubit as control). A bridging entanglement is then applied
    via a designated CNOT between qubit 1 (in Cluster 1) and qubit 6 (in Cluster 2) to capture global
    inter-feature correlations. 
    
    The overall circuit is given by:
        U(x) = U_bridge [ ⨂_clusters U_cluster ] (∏₍i=0₎⁷⁹ R₍a(i)₎(π · xᵢ) )
    where a(i) determines the rotation axis based on i mod 3.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Cyclic Distributed Clustered Entangled Feature Map.

        Args:
            n_qubits (int): Number of qubits available in the quantum circuit. For a 10-qubit simulator, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Distributed Clustered Entangled Feature Map.
        
        The steps are as follows:
          1. For each feature i (i = 0, ..., 79):
             - Assign the feature to qubit q = i mod n_qubits.
             - Compute the rotation angle as θ = π * x[i].
             - Apply a rotation gate according to the rule:
                   if (i mod 3 == 0): apply RZ
                   if (i mod 3 == 1): apply RX
                   if (i mod 3 == 2): apply RY
          2. Partition the qubits into two clusters. For example, for a 10-qubit circuit:
             - Cluster 1: qubits 0, 1, 2, 3, 4
             - Cluster 2: qubits 5, 6, 7, 8, 9
          3. Within each cluster, apply intra-cluster entanglement by executing a CNOT gate for every pair of qubits (q, p) with q < p.
          4. Finally, apply a bridging entanglement between the clusters via a CNOT gate from qubit 1 to qubit 6.
          
        Args:
            x (np.ndarray): Input data array of shape (80,), with each element normalized in [0.0, 1.0].
        """
        # Apply rotation gates controlled by each feature
        for i in range(80):
            qubit: int = i % self.n_qubits
            angle: float = np.pi * x[i]
            # Cycle through rotation axes based on i mod 3
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:  # i % 3 == 2
                qml.RY(phi=angle, wires=[qubit])
        
        # Partition the qubits into two clusters
        cluster_boundary: int = self.n_qubits // 2
        cluster1: list = list(range(0, cluster_boundary))
        cluster2: list = list(range(cluster_boundary, self.n_qubits))
        
        # Intra-cluster entanglement: apply all-to-all CNOTs within each cluster
        for cluster in [cluster1, cluster2]:
            for idx in range(len(cluster)):
                for jdx in range(idx + 1, len(cluster)):
                    qml.CNOT(wires=[cluster[idx], cluster[jdx]])
        
        # Bridging entanglement: connect the two clusters.
        # Here we use a designated CNOT between qubit 1 (from cluster 1) and qubit 6 (from cluster 2).
        if self.n_qubits > 6:  # ensure qubit indices 1 and 6 exist
            qml.CNOT(wires=[1, 6])
        
        # End of feature map circuit
        return
