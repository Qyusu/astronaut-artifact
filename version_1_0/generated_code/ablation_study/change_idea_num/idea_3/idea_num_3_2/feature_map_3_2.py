import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformNormalizedRotationMap(BaseFeatureMap):
    """Uniform Normalized-Rotation Map feature map.

    This feature map uniformly partitions the 80-dimensional (pre-normalized) input into 8 groups (layers)
    of 10 features each. In a preliminary calibration step, a fixed linear normalization function f(x) = a*x + b
    is applied to each feature, where the parameters a and b are computed from the training data's PCA statistics.
    Each normalized feature is then encoded using paired R_z and R_x rotations with angles computed as π multiplied
    by the normalized feature value (i.e., π·f(x)).

    After the local rotations in each layer, a consistent ring entanglement pattern is applied via cyclic CNOT gates
    to mix the quantum states. This design leverages non-trainable, linear transformations to ensure stability in the
    quantum kernel and is particularly suited for noisy NISQ devices.

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10). Must be a divisor of 80.
        a (float): Slope parameter for the fixed linear normalization function f(x) = a*x + b (default: 1.0).
        b (float): Intercept parameter for the fixed linear normalization function f(x) = a*x + b (default: 0.0).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0) -> None:
        """Initialize the Uniform Normalized-Rotation Map feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
            b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must be a divisor of 80.")
        self.n_layers = 80 // self.n_qubits  # Expected layers: 8
        self.a = a
        self.b = b
        self.feature_scale = np.pi  # Rotation scaling factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Normalized-Rotation Map feature map.

        The input vector x (of shape (80,)) is pre-normalized externally. This function applies an additional fixed
        linear normalization f(x) = a*x + b to each feature, then encodes the features using paired R_z and R_x rotations
        with angles computed as π * f(x). After the rotations in each layer, a ring entanglement pattern is applied
        via cyclic CNOT gates.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Process each layer
        for layer in range(self.n_layers):
            # Apply rotations for each qubit in the current layer
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                # Apply fixed linear normalization: f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                # Compute rotation angle = π * f(x)
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Apply ring entanglement via cyclic CNOT gates
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
