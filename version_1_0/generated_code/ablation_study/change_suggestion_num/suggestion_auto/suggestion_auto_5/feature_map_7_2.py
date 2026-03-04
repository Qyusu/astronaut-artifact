import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed


class CorrelationGuidedGroupingFinalAdaptiveGlobalEntanglementRYFeatureMap(BaseFeatureMap):
    """
    Correlation-Guided Grouping with Final Adaptive Global Entanglement RY Feature Map.

    This feature map implements a two-stage process:
      1. Intra-group encoding: The 80 normalized PCA features are assumed to be grouped into 8 clusters.
         Each cluster (of 10 features) is encoded in a 10-qubit circuit layer. For a given cluster, every qubit
         undergoes a linear RY rotation with angle π * x, followed by a cyclic arrangement of CZ gates among the 10
         qubits to capture intra-group correlations.
      2. Final adaptive global entanglement: For each cluster, a representative value is computed (here, the mean
         of the cluster features). A representative qubit is selected for each group (using wires 0 through 7).
         Then, for every pair of groups (i, j), a CZ gate is applied between their representative qubits if the
         product of their representative values exceeds a threshold τ. This acts as a proxy for statistically significant
         inter-group correlations.

    Note:
      - The correlation-based grouping is assumed to be performed offline, and here we simply partition the 80 features
        into 8 consecutive groups of 10.
      - The final global entanglement stage uses a simple product of group means to simulate the correlation test.

    Args:
        n_qubits (int): Number of qubits of the quantum circuit (should be 10 for the simulator).
        reps (int, optional): Number of clusters/layers. Defaults to 8, corresponding to 80 features in total.
        tau (float, optional): Threshold for applying global entanglement between representative qubits. 
                                 Defaults to 0.3.
    """

    def __init__(self, n_qubits: int, reps: int = 8, tau: float = 0.3) -> None:
        """Initialize the CorrelationGuidedGroupingFinalAdaptiveGlobalEntanglementRYFeatureMap.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of clusters/layers. Defaults to 8.
            tau (float, optional): Threshold for final global entanglement. Defaults to 0.3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Total number of features (80 expected)
        self.tau: float = tau

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Correlation-Guided Grouping with Final Adaptive Global Entanglement RY Feature Map.

        The 80-dimensional input is partitioned (offline assumed grouping) into 8 clusters of 10 features each.
        For each cluster (layer):
          - Apply RY rotations on all qubits with angles π * feature_value.
          - Apply cyclic CZ gates among the 10 qubits to capture intra-group correlations.
        After processing all clusters, a final global entanglement stage is applied.
        For each cluster, a representative value is computed as the mean of its features. Then, using the first 8 qubits
        (one per cluster) as representatives, CZ gates are applied between pairs if the product of their representative
        values exceeds the threshold τ.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # List to store representative values (one per group)
        group_representatives = []

        # Intra-group encoding for each cluster/layer
        for layer in range(self.reps):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            group_features = x[start_idx:end_idx]

            # Apply linear RY rotations for each qubit in the group
            for qubit in range(self.n_qubits):
                angle = np.pi * float(group_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # Apply cyclic entanglement: CZ gates between each qubit and its neighbor (forming a ring)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Compute representative value for this group (using mean as a simple robust statistic)
            rep_value = float(np.mean(group_features))
            group_representatives.append(rep_value)

        # Final Adaptive Global Entanglement stage
        # For final global entanglement, select a representative qubit for each group.
        # Here, we assume the representative qubit for group 'l' is the qubit with wire index 'l', assuming reps <= n_qubits.
        representative_wires = list(range(self.reps))

        # For every pair of groups, apply a CZ gate if the product of their representative values meets or exceeds tau.
        # This product is used as a proxy for significant inter-group correlation.
        for i in range(len(group_representatives)):
            for j in range(i + 1, len(group_representatives)):
                if group_representatives[i] * group_representatives[j] >= self.tau:
                    qml.CZ(wires=[representative_wires[i], representative_wires[j]])
