import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class FinalGlobalConsolidationRYFeatureMap(BaseFeatureMap):
    """
    Final Global Consolidation RY Feature Map.

    This feature map partitions the input 80-dimensional vector into 8 groups of 10 features each.
    Each group is independently encoded on a 10-qubit system by applying RY rotations (with angle π * feature)
    on every qubit, followed by a cyclic entanglement stage linking adjacent qubits with CZ gates (with wrap-around).
    After processing all 8 groups, a final global entanglement stage is applied using a fixed pairing set
    S = {(1,6), (2,7), (3,8), (4,9), (5,10)}, which in 0-indexed notation is {(0,5), (1,6), (2,7), (3,8), (4,9)}.

    The overall unitary is given by:
        U(x) = [ ∏_{l=0}^{7} ( ⊗_{i=1}^{10} RY(π * x_{10l+i}) ⋅ ∏_{i=1}^{10} CZ_{i,i+1} ) ] ⋅ ( ∏_{(j,k) ∈ S} CZ_{j,k} )

    Args:
        n_qubits (int): Number of qubits (should be 10 for the simulator).
        reps (int, optional): Number of feature groups. Defaults to 8 (total 80 features).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Final Global Consolidation RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10).
            reps (int, optional): Number of feature groups. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Expected to be 80 features for n_qubits=10

        # Define the fixed global pairing set S (converted from 1-indexed to 0-indexed):
        # Original S = {(1,6), (2,7), (3,8), (4,9), (5,10)} becomes {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.global_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Final Global Consolidation RY Feature Map.

        The 80-dimensional input vector is partitioned into 8 groups of 10 features each.
        For each group, the following operations are applied on the 10-qubit system:
          1. RY rotations are applied to each qubit with angle π * feature_value.
          2. A cyclic entanglement stage is executed by applying CZ gates between consecutive qubits (with wrap-around).
        After all groups have been processed, a final global entanglement step using a fixed pairing set consolidates
        the encoded information.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each feature group sequentially
        for group in range(self.reps):
            start_idx = group * self.n_qubits
            end_idx = start_idx + self.n_qubits
            group_features = x[start_idx:end_idx]

            # 1. Apply RY rotations on each qubit in the group
            for qubit in range(self.n_qubits):
                angle = np.pi * float(group_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Apply cyclic entanglement: CZ gate between each qubit and its neighbor (with wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

        # Final global entanglement stage to consolidate information across all groups
        for (wire1, wire2) in self.global_pairs:
            qml.CZ(wires=[wire1, wire2])
