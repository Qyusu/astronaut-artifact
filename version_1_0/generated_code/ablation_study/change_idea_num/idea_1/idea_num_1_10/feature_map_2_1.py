import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class InterleavedRotationsFullyConnectedEntanglement(BaseFeatureMap):
    """
    Interleaved Rotations with Fully-Connected Entanglement feature map.

    This feature map first splits an 80-dimensional input vector evenly across the available qubits.
    For instance, with 10 qubits, each qubit receives 8 features. These 8 features are divided into two
    subsets (blocks) of 4 features each. In the first block, each qubit undergoes a sequence of alternating
    RY and RZ rotations, where the rotation angle is computed as π multiplied by the normalized feature value.
    A fully-connected entanglement layer is then applied, where CZ gates are used to entangle every pair of qubits.
    Next, a second block of rotations is applied using the remaining 4 features per qubit (again alternating
    between RY and RZ), followed by a final fully-connected entanglement layer.

    This interleaved structure reinforces local feature encoding while globally integrating correlations
    across all qubits.

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        subblock_size (int): Number of features per block on each qubit. For an 8-feature-per-qubit encoding,
                             this should be 4. Default is 4.
    """

    def __init__(self, n_qubits: int = 10, subblock_size: int = 4) -> None:
        """
        Initialize the InterleavedRotationsFullyConnectedEntanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            subblock_size (int, optional): Number of features per rotation block per qubit. Each qubit will receive
                                           2 * subblock_size features. Default is 4 (resulting in 8 features per qubit).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.subblock_size: int = subblock_size

    def feature_map(self, x: np.ndarray) -> None:
        """
        Apply the feature map to the quantum circuit.

        The function encodes an 80-dimensional input vector into a quantum state by first distributing the features
        evenly across the qubits. Each qubit receives 2 * subblock_size features (e.g. 8 features when subblock_size=4).
        The encoding is performed in two sequential rotation blocks using alternating RY and RZ rotations with angles
        set to π * feature_value. Between these blocks, fully-connected entanglement layers are applied using CZ gates
        to correlate every pair of qubits.

        Args:
            x (np.ndarray): 1D input data array of shape (n_qubits * 2 * subblock_size,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 2 * self.subblock_size
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 2 * subblock_size).")

        # Determine the number of features assigned to each qubit
        features_per_qubit = total_features // self.n_qubits

        # First rotation block (first half of features per qubit)
        for qubit in range(self.n_qubits):
            start_idx = qubit * features_per_qubit
            # First block uses the first subblock_size features for each qubit
            for j in range(self.subblock_size):
                feature = x[start_idx + j]
                angle = np.pi * feature
                # Alternate between RY and RZ: even index -> RY, odd index -> RZ
                if j % 2 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

        # First fully-connected entanglement layer: apply CZ between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Second rotation block (second half of features per qubit)
        for qubit in range(self.n_qubits):
            start_idx = qubit * features_per_qubit + self.subblock_size
            # Second block uses the remaining subblock_size features
            for j in range(self.subblock_size):
                feature = x[start_idx + j]
                angle = np.pi * feature
                if j % 2 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

        # Second fully-connected entanglement layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
