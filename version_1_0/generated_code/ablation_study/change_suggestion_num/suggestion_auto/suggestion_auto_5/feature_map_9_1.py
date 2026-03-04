import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class HierarchicalCorrelationGuidedRYFeatureMapWithFinalGlobalEntanglement(BaseFeatureMap):
    """
    Hierarchical Correlation-Guided RY Feature Map with Final Global Entanglement.

    This feature map assumes that the 80 normalized PCA features have been preprocessed offline and reordered
    (using measures such as PCA loadings and mutual information) so that strongly correlated features are clustered
    into 8 groups of 10 features each. For each group, the following operations are applied on a 10-qubit register:
      1. Each feature is encoded via a single-qubit RY rotation with rotation angle π times the feature value.
      2. A cyclic entanglement layer is applied by connecting adjacent qubits in a circular fashion,
         i.e. CZ between qubit i and qubit i+1 for i = 0,...,8 and an extra CZ connecting qubit 9 back to qubit 0.
      3. An intra-group entanglement stage is applied using a fixed pairing set S = {(1,6), (2,7), (3,8), (4,9), (5,10)}
         which in 0-indexed notation becomes {(0,5), (1,6), (2,7), (3,8), (4,9)}.
    After processing all 8 groups sequentially on the same 10-qubit register, a final global entanglement
    stage is applied. This stage interconnects representative qubits from each group (here chosen as the first qubit
    of each group) using an all-to-all CZ connectivity among them. In this implementation, we use the first 8 wires
    (i.e. wires 0 through 7) as the representative qubits for the 8 groups, and apply CZ between every pair.

    Note:
        - The circuit is built for a fixed 10-qubit simulator (n_qubits=10), with 8 sequential groups encoding 80 features.
        - It is assumed that the input vector x is already reordered based on offline statistical measures.

    Formula:
        U(x) = [ ∏_{l=1}^{8} ( ( ⊗_{i=1}^{10} RY(π * x_{σ(l,i)}) ) · ( ∏_{i=1}^{9} CZ_{i,i+1} · CZ_{10,1} ) · ( ∏_{(j,k) ∈ S} CZ_{j,k} ) ]
               · ( ∏_{1 ≤ a < b ≤ 8} CZ_{q(a),q(b)} )

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for the simulator).
        reps (int, optional): Number of feature groups. Defaults to 8 (which yields 80 features).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Hierarchical Correlation-Guided RY Feature Map with Final Global Entanglement.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            reps (int, optional): Number of feature groups. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Expected to be 80 features for n_qubits=10

        # Fixed intra-group pairing set S (using 0-indexed notation):
        # Original S = {(1,6), (2,7), (3,8), (4,9), (5,10)} becomes {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.intra_group_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # For the final global entanglement stage, we designate the representative qubit from each group.
        # Since we process 8 groups sequentially onto the same 10-qubit register,
        # we use the first 8 wires as the representatives (i.e. wires 0 through 7).
        self.global_rep_wires = list(range(self.reps))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Correlation-Guided RY Feature Map with Final Global Entanglement.

        The 80-dimensional input vector is assumed to be preprocessed and reordered such that high-correlation features
        are grouped together. The vector is partitioned into 8 groups of 10 features, with each group processed as follows:
          1. Encode each feature via an RY rotation on a 10-qubit register (angle = π * feature_value).
          2. Apply a cyclic entanglement layer by connecting adjacent qubits in a circular manner.
          3. Apply an intra-group entanglement stage using a fixed non-adjacent pairing set S.
        Finally, a global entanglement stage connects the representative qubits (first qubit of each group) using all-to-all
        CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each of the 8 groups sequentially
        for group in range(self.reps):
            start_idx = group * self.n_qubits
            end_idx = start_idx + self.n_qubits
            # Extract the group features; assumes x is preordered based on correlation metrics
            group_features = x[start_idx:end_idx]

            # 1. Data Encoding: Apply RY rotations to each qubit using π * feature_value
            for qubit in range(self.n_qubits):
                angle = np.pi * float(group_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Cyclic Entanglement: Connect each qubit to its neighbor in a circular fashion
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits  # ensures qubit 9 connects back to qubit 0
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Intra-group Entanglement: Apply CZ gates based on the fixed pairing set S
            for (wire_a, wire_b) in self.intra_group_pairs:
                qml.CZ(wires=[wire_a, wire_b])

        # Final Global Entanglement: Interconnect the representative qubits from each group (wires 0 to 7) using all-to-all CZ gates
        num_reps = len(self.global_rep_wires)
        for i in range(num_reps):
            for j in range(i + 1, num_reps):
                qml.CZ(wires=[self.global_rep_wires[i], self.global_rep_wires[j]])
