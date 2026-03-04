import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PureLocalDualAxisMapWithFixedOrdering(BaseFeatureMap):
    """Pure Local Dual-Axis Map with Fixed Ordering.

    This feature map encodes an 80-dimensional PCA-reduced feature vector via a strictly local dual-axis scheme.
    The 80 features are uniformly split into 4 layers, with each layer assigning 20 features to a 10-qubit subsystem
    (i.e., 2 features per qubit). For each qubit in a layer, the first feature is encoded using an Rz rotation with an
    angle equal to π·α times its normalized value, and the second feature is encoded using an Rx rotation with the same
    scaling factor. Following these local rotations, a cyclic ring entanglement block is applied using CNOT gates arranged
    in a closed loop to mix the qubit states only within each layer.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Pure Local Dual-Axis Map with Fixed Ordering.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
            alpha (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pure Local Dual-Axis Map with Fixed Ordering.

        The input feature vector x is expected to be a 1D NumPy array with 80 normalized features.
        These features are split uniformly into 4 layers (20 features per layer). In each layer, every qubit encodes 2 features
        as follows:
          - The first feature (at index 2*(layer*n_qubits + qubit)) is encoded with an Rz rotation with angle = π * alpha * feature,
          - The second feature (at index 2*(layer*n_qubits + qubit) + 1) is encoded with an Rx rotation with angle = π * alpha * feature.
        After the local encoding for each layer, a cyclic ring entanglement is created by applying CNOT gates between neighboring qubits
        (with wrap-around).

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        required_features = 4 * 2 * self.n_qubits  # 4 layers * 2 features per qubit * n_qubits
        if len(x) != required_features:
            raise ValueError(f"Input feature vector length must be {required_features}, but got {len(x)}.")

        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer

        for layer in range(num_layers):
            base_offset = layer * features_per_layer
            # Local encoding: apply Rz and Rx rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                idx_rz = base_offset + 2 * qubit       # First feature for Rz rotation
                idx_rx = base_offset + 2 * qubit + 1   # Second feature for Rx rotation
                qml.RZ(phi=np.pi * self.alpha * x[idx_rz], wires=qubit)
                qml.RX(phi=np.pi * self.alpha * x[idx_rx], wires=qubit)
            
            # Intra-layer cyclic ring entanglement: connect each qubit to its neighbor in a closed loop
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
