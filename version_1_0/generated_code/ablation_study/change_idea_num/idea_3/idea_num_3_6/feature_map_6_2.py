import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithRevisedScalingAndPostRotationChainCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Revised Scaling and Post-Rotation Chain CZ Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The input is uniformly divided into 4 layers (each of 20 features). Within each layer, the first 10 features
    are used to perform RX rotations and the subsequent 10 features to perform RY rotations on each of the 10 qubits.
    The rotation angles are computed as (π/2) times the corresponding feature value, providing a conservative scaling
    to avoid over-rotation. After all rotation operations from all layers are applied, a chain entanglement is
    implemented by sequentially applying CZ gates between adjacent qubits (from qubit 0 to qubit 8). This post-rotation
    entanglement promotes local inter-qubit mixing, resulting in the quantum kernel
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Scaling factor for rotation angles (default: π/2).
      - num_layers (int): Number of layers (default: 4, yielding 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi/2, num_layers: int = 4) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π/2).
            num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Revised Scaling and Post-Rotation Chain CZ Entanglement.

        The input vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x.
          2. For each qubit j (0 ≤ j < 10):
             a. Apply an RX rotation with angle = (π/2) * x[20*l + j].
             b. Apply an RY rotation with angle = (π/2) * x[20*l + j + 10].
        Once all rotations across all layers have been applied, a chain entanglement is introduced via CZ gates
        connecting adjacent qubits (from qubit 0 to qubit 8).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        # Apply rotations for each layer
        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            for qubit in range(self.n_qubits):
                # RX rotation using feature from the first half of the layer
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
                
                # RY rotation using feature from the second half of the layer
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

        # Apply post-rotation chain entanglement using CZ gates between adjacent qubits (q0->q1, ..., q8->q9)
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
