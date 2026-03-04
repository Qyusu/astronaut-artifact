import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# This implementation is based on the idea of "Adaptive Subspace Partitioning with Layered Global and Local Entanglement".
# The 80 input features are partitioned into five subsets of 16 features each. Each subset is encoded
# on the quantum computer via cyclic round-robin assignment of rotation gates (Rx, Ry, Rz), with the
# rotation angle set to π times the feature value. After encoding, qubits are divided into two local groups
# on which a complete graph of CZ gates is applied to create strong local correlations. Finally, a global
# entanglement layer is applied using a complete graph of CZ gates across all qubits to mix the quantum states.


class AdaptiveFeatureMap(BaseFeatureMap):
    """Adaptive Subspace Partitioning with Layered Global and Local Entanglement feature map.

    This feature map partitions an 80-dimensional input into five subsets of 16 features each and encodes each
    feature using a cyclic round-robin sequence of rotation gates (Rx, Ry, Rz) with an angle of π times the
    input feature value. After encoding, the qubits are divided into two local groups where complete graph
    CZ entanglement is applied. Finally, a global entanglement layer using a complete graph of CZ gates is
    applied across all qubits.
    """

    def __init__(self, n_qubits: int, global_round: int = 1) -> None:
        """Initialize the Adaptive Feature Map.

        Args:
            n_qubits (int): number of qubits
            global_round (int, optional): number of rounds for global entanglement. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Define feature partitioning hyperparameters
        self.n_subsets: int = 5      # Number of subsets (5 subsets of 16 features each = 80 features)
        self.subset_size: int = 16   
        self.total_features: int = 80

        # Hyperparameter for global entanglement rounds
        self.global_round: int = global_round

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.

        The input 80-dimensional vector is partitioned into five subsets. Each subset is encoded across the qubits
        using a cyclic round-robin of rotation gates (Rx, Ry, Rz), where each rotation angle is π times the feature value.
        After encoding, qubits are divided into two local groups for complete graph entanglement via CZ gates.
        Lastly, a global entanglement layer using a complete graph of CZ gates is applied.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Check input dimensions
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, got {x.shape[0]}")

        # Encoding Stage: Partition into 5 subsets and encode each feature using a cyclic round-robin assignment
        for subset in range(self.n_subsets):
            base_idx = subset * self.subset_size
            for j in range(self.subset_size):
                # Determine the target qubit (cyclic round-robin assignment)
                wire = j % self.n_qubits
                # Compute rotation angle
                angle = np.pi * x[base_idx + j]
                
                # Choose rotation axis in cyclic order: Rx, Ry, Rz
                if j % 3 == 0:
                    qml.RX(phi=angle, wires=[wire])
                elif j % 3 == 1:
                    qml.RY(phi=angle, wires=[wire])
                else:
                    qml.RZ(phi=angle, wires=[wire])

        # Local Entanglement: Divide qubits into two groups and apply complete graph CZ gates within each group
        # For a typical 10-qubit system, group1: qubits [0,1,...,4], group2: qubits [5,6,...,9]
        group1 = list(range(self.n_qubits // 2))
        group2 = list(range(self.n_qubits // 2, self.n_qubits))

        # Apply complete graph CZ entanglement within group 1
        for i in range(len(group1)):
            for j in range(i + 1, len(group1)):
                qml.CZ(wires=[group1[i], group1[j]])

        # Apply complete graph CZ entanglement within group 2
        for i in range(len(group2)):
            for j in range(i + 1, len(group2)):
                qml.CZ(wires=[group2[i], group2[j]])

        # Global Entanglement: Apply complete graph of CZ gates across all qubits
        for _ in range(self.global_round):
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
