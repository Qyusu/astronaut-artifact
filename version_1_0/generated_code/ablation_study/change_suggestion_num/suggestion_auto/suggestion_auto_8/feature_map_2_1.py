import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# The Correlation-Aware Distributed Feature Map reorders the 80 PCA-reduced features
# such that features that might be correlated (adjacent in the original ordering) are
# distributed evenly across all qubits. Each qubit encodes its assigned features using
# a repeating sequence of rotations: RZ, RX, and RY, with rotation angles given by θ = π * x.
# Two entanglement layers are applied subsequently: a ring of CNOT gates and a cross-connected
# layer linking qubit i with the qubit at (i + floor(Q/2)) mod Q.


class CorrelationAwareDistributedFeatureMap(BaseFeatureMap):
    """Correlation-Aware Distributed Feature Map class.

    This feature map reorders the 80-dimensional PCA-reduced input features using a fixed
    permutation that distributes highly correlated features across qubits. Each qubit encodes
    its assigned features via a cyclic sequence of rotation gates (RZ, RX, RY), with angles
    linearly mapped as θ = π * x. Two entanglement layers are added: a ring of CNOT gates
    linking adjacent qubits and a cross-connected CNOT layer linking qubit i with qubit ((i + floor(Q/2)) mod Q).

    Args:
        BaseFeatureMap: Base class for quantum feature maps.
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Correlation-Aware Distributed Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of qubit count,
                            the current execution will be on a 10-qubit simulator.
            total_features (int, optional): Total number of features. Defaults to 80.

        Raises:
            ValueError: If the total number of features is not divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # Ensure that features can be evenly distributed among qubits
        if total_features % n_qubits != 0:
            raise ValueError("Total number of features must be divisible by the number of qubits.")

        self.features_per_qubit: int = total_features // n_qubits

        # Create a fixed permutation that distributes adjacent (and potentially correlated)
        # features across different qubits. The idea is to assign features in a round-robin fashion.
        # For example, for n_qubits = 10 and total_features = 80, qubit 0 gets features at indices
        # [0, 10, 20, ..., 70], qubit 1 gets indices [1, 11, 21, ..., 71], etc.
        self.permutation: np.ndarray = np.concatenate([
            np.arange(start=i, stop=total_features, step=n_qubits) for i in range(n_qubits)
        ])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Correlation-Aware Distributed Feature Map.

        The input 80-dimensional PCA data is first reordered using a fixed permutation that
        distributes correlated features across qubits. Each qubit then encodes its assigned
        features via a cyclic sequence of rotations (RZ, RX, RY) with angles θ = π * x. Finally,
        two entanglement layers are applied: a ring of CNOT gates and a cross-connected layer.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        # Apply the fixed permutation to reorder the features
        x_permuted: np.ndarray = x[self.permutation]

        # Reshape the permuted features into a matrix where each row corresponds to a qubit
        # and each column corresponds to the feature values assigned to that qubit.
        features_matrix: np.ndarray = x_permuted.reshape(self.n_qubits, self.features_per_qubit)

        # For each qubit, apply a sequence of single-qubit rotations encoding its assigned features
        for qubit in range(self.n_qubits):
            for j in range(self.features_per_qubit):
                # Map the feature value to a rotation angle using θ = π * x
                angle: float = np.pi * features_matrix[qubit, j]
                # Cycle through RZ, RX, and RY operations
                if j % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif j % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # First entanglement layer: Create a ring of CNOT gates linking each qubit to its neighbor
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # Second entanglement layer: Cross-connected CNOT gates linking qubit i with qubit (i + floor(Q/2)) mod Q
        shift: int = self.n_qubits // 2
        for qubit in range(self.n_qubits):
            target_qubit: int = (qubit + shift) % self.n_qubits
            qml.CNOT(wires=[qubit, target_qubit])
