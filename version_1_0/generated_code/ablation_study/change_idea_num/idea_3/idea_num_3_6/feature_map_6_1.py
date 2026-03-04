import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithPostRotationRingCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Post-Rotation Ring CZ Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input vector into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers, with each layer responsible for 20 features.
    For each layer, every one of the 10 qubits undergoes two consecutive rotations:
      - An RX rotation with an angle equal to scaling_factor * feature, using one of the first 10 features of the layer,
      - Followed by an RY rotation with an angle equal to scaling_factor * feature, using one of the subsequent 10 features.
    All Rx and Ry rotations across all layers are applied before any entanglement operations.
    After completing all rotations, a uniform ring entanglement is introduced via CZ gates that connect each qubit j
    with qubit (j+1) mod n_qubits, forming a closed loop. This staged approach ensures that the classical feature
    information is fully embedded before the entanglement mixes the qubit states, yielding a robust quantum kernel
    defined as K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - scaling_factor (float): Scaling factor for the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Post-Rotation Ring CZ Entanglement.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Post-Rotation Ring CZ Entanglement.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x.
          2. For each qubit j (0 ≤ j < 10):
             a. Apply an RX rotation with angle = scaling_factor * x[20*l + j].
             b. Apply an RY rotation with angle = scaling_factor * x[20*l + j + 10].
        After all rotation operations are complete, apply ring entanglement by adding CZ gates connecting
        each qubit j with qubit (j+1) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        # Apply all RX and RY rotations for each layer
        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Apply RX rotations for qubits 0 to 9
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            # Apply RY rotations for qubits 0 to 9
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

        # After all rotations, apply uniform ring entanglement using CZ gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
