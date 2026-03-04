import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Fully-Connected Expanded Rotation Map Feature Map.

    In this feature map, an 80-dimensional input is encoded using a hybrid overlapping strategy
    where each qubit receives contributions from a deliberately overlapping subset of features.
    Each qubit applies a rotation block that sequentially performs rotations about the X, Y, and Z
    axes with angles linearly scaled by the input: RX with (π/4)*x, RY with π*x, and RZ with (π/2)*x.
    Following the rotations, a fully-connected entanglement layer is applied with controlled-Z (CZ) gates
    connecting every pair of qubits. This sequence is repeated over multiple layers (default L=3) to
    progressively amplify inter-qubit correlations, enhancing the quantum feature space for QSVM classification.
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16) -> None:
        """Initialize the Hybrid Fully-Connected Expanded Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits. Although the design is general, this implementation
                            is executed on a 10-qubit simulator.
            reps (int, optional): Number of layers (repetitions) in the feature map. Default is 3.
            window_size (int, optional): Number of features each qubit uses in its rotation block. 
                                         Default is 16.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size

        # Assume the input feature vector has 80 dimensions
        self.feature_dim: int = 80

        # Define overlapping feature index sets O_j for each qubit.
        # For qubits 0 to n_qubits-2, use a fixed stride, and for the last qubit, ensure coverage of the last features.
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        self.qubit_feature_indices = []
        for j in range(self.n_qubits - 1):
            start = j * stride
            end = start + self.window_size
            self.qubit_feature_indices.append((start, end))
        # For the last qubit, ensure it covers until the end of the feature vector
        self.qubit_feature_indices.append((self.feature_dim - self.window_size, self.feature_dim))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Hybrid Fully-Connected Expanded Rotation Map feature map.

        The 80-dimensional input is encoded onto the qubits using overlapping subsets of features.
        For each qubit, the features in its assigned block drive a sequence of rotations:
            - RX with angle (π/4) * x
            - RY with angle π * x
            - RZ with angle (π/2) * x
        Following the rotations on all qubits, a fully-connected entanglement layer is applied
        using CZ gates between every pair of qubits. This block is repeated for several layers (default 3).

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Define rotation angle scaling factors
        factor_rx = np.pi / 4
        factor_ry = np.pi
        factor_rz = np.pi / 2

        for layer in range(self.reps):
            # Apply rotation blocks for each qubit with its overlapping feature set
            for qubit in range(self.n_qubits):
                start, end = self.qubit_feature_indices[qubit]
                # Ensure we do not exceed the input dimension
                for idx in range(start, min(end, len(x))):
                    angle = x[idx]
                    qml.RX(phi=factor_rx * angle, wires=[qubit])
                    qml.RY(phi=factor_ry * angle, wires=[qubit])
                    qml.RZ(phi=factor_rz * angle, wires=[qubit])
            
            # Fully-connected entanglement layer: apply a CZ gate between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
