import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GlobalPostRotationRingEntanglementBiaxialMap(BaseFeatureMap):
    """Global Post-Rotation Ring Entanglement Biaxial Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers, with each layer contributing 20 features.
    In each layer, the encoding is performed in two stages:
      1. Each qubit undergoes an RX rotation with an angle equal to π times its corresponding feature
         value from the first half of the layer.
      2. Immediately following, each qubit undergoes an RY rotation with an angle equal to π times its
         corresponding feature from the second half of the layer.
    No intra-layer entanglement is applied between these rotations. Instead, after all layers have been processed
    sequentially, a final global ring entanglement is executed by applying CZ gates in a closed-loop configuration
    that connects each qubit with its neighbor (i.e., qubit j with qubit (j+1) mod 10).

    This approach isolates the effect of full feature embedding prior to applying a consolidated entanglement step,
    thereby yielding a robust quantum kernel defined as:
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Scaling factor for rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Global Post-Rotation Ring Entanglement Biaxial Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Global Post-Rotation Ring Entanglement Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x (indices 20*l to 20*l+19).
          2. For each qubit j (0 ≤ j < 10):
             - Apply an RX rotation with angle = scaling_factor * x[20*l + j].
          3. For each qubit j (0 ≤ j < 10):
             - Apply an RY rotation with angle = scaling_factor * x[20*l + 10 + j].
        After processing all layers, apply a global ring entanglement by executing CZ gates that connect
        each qubit j with qubit ((j+1) mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: if the features are not already in [0, 1], normalize them
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        # Apply rotations for each layer sequentially
        for layer in range(self.num_layers):
            base_idx = layer * self.n_qubits * 2
            # RX rotations using the first half of the features
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_idx + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            # RY rotations using the second half of the features
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_idx + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

        # After all layers have been processed, apply the global ring entanglement
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
