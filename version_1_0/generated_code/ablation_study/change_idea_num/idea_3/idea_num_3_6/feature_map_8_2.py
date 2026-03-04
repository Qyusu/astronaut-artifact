import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DifferentiatedScalingWithHardwareOptimizedRingEntanglement(BaseFeatureMap):
    """Differentiated Scaling with Hardware-Optimized Ring Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The input is uniformly divided into 4 layers, with each layer responsible for 20 features.
    In each layer, every qubit undergoes two successive rotations:
      - An RX rotation with an angle equal to π multiplied by the corresponding feature from the first half of the layer.
      - An RY rotation with an angle equal to 1.05π multiplied by the corresponding feature from the second half of the layer.
    After applying the rotations for each layer, a full ring entanglement is applied by executing CZ gates connecting each
    qubit j to qubit (j+1) mod 10. This entanglement topology is optimized to mimic the native hardware connectivity,
    helping to minimize circuit depth and error rates while maintaining a robust, linear quantum feature embedding.

    The resulting quantum kernel is defined as
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
      - rx_scaling (float): Scaling factor for RX rotations (default: π).
      - ry_scaling (float): Scaling factor for RY rotations (default: 1.05π).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 4, rx_scaling: float = np.pi, ry_scaling: float = 1.05 * np.pi) -> None:
        """Initialize the Differentiated Scaling with Hardware-Optimized Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
            rx_scaling (float): Scaling factor for RX rotations (default: π).
            ry_scaling (float): Scaling factor for RY rotations (default: 1.05π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.rx_scaling = rx_scaling
        self.ry_scaling = ry_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Differentiated Scaling with Hardware-Optimized Ring Entanglement feature map.

        The input vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (from 0 to num_layers-1):
          1. A block of 20 features is extracted from x.
          2. For each qubit j (0 ≤ j < n_qubits):
             - An RX rotation is applied with angle = rx_scaling * x[20*l + j].
          3. For each qubit j, an RY rotation is applied with angle = ry_scaling * x[20*l + n_qubits + j].
          4. After the rotations in the layer, a ring entanglement is applied by executing CZ gates
             connecting each qubit j with qubit ((j+1) mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: if x is not already in [0, 1], normalize it
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Apply RX rotations for the first half of the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.rx_scaling * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            # Apply RY rotations for the second half of the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.ry_scaling * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            # Apply ring entanglement within the layer via CZ gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
