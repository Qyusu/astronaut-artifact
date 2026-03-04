import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithConsolidatedUniformRingEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Consolidated Uniform Ring Entanglement (Low Depth).

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers, with each layer responsible for encoding 20 features onto 10 qubits.
    Within each layer, every qubit undergoes two consecutive rotations:
      - An RX rotation with an angle set to scaling_factor * feature (using the first 10 features of the layer),
      - Followed by an RY rotation with an angle set to scaling_factor * feature (using the subsequent 10 features).
    All rotational encoding is applied across all layers first. Afterward, a single consolidated ring entanglement is executed
    by applying hardware-native CZ gates in a closed-loop configuration that connects each qubit j with qubit (j+1) mod n_qubits.
    This approach minimizes circuit depth and error accumulation while preserving the embedded feature structure.

    The resulting quantum kernel is defined as:
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - scaling_factor (float): Scaling factor for the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, yielding 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Consolidated Uniform Ring Entanglement.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Consolidated Uniform Ring Entanglement.

        The input vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer, RX and RY rotations are applied to each qubit using the corresponding features.
        After all rotations have been applied, a consolidated ring entanglement is executed by applying CZ gates
        in a closed-loop configuration connecting each qubit j with qubit (j+1) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        # Apply rotations for each layer
        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

        # Apply consolidated ring entanglement using CZ gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
