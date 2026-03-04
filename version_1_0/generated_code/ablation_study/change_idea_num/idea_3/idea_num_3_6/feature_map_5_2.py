import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithHybridStarRingCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Hybrid Star-Ring CZ Entanglement.

    This feature map encodes an 80-dimensional input (post-PCA) into a quantum circuit on a 10-qubit system.
    The input is uniformly divided into 4 layers, each responsible for 20 features. Within each layer, the 10 qubits
    undergo sequential rotations: first an RX rotation and then an RY rotation. The rotation angles are computed as
    scaling_factor multiplied by the corresponding feature value, where scaling_factor defaults to π. 
    After the data embedding via rotations, the entanglement stage is performed in two parts:
      1. A ring entanglement: CZ gates are applied to connect each qubit j with qubit (j+1) mod 10, forming a closed loop.
      2. A star entanglement: the central qubit (qubit 0) is coupled to all other qubits via CZ gates.
    This hybrid entanglement structure enhances both local and global inter-qubit correlations, yielding an effective
    quantum kernel K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - scaling_factor (float): Fixed scaling factor for rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Hybrid Star-Ring CZ Entanglement.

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
        """Construct the quantum circuit for the Biaxial Feature Map with Hybrid Star-Ring CZ Entanglement.

        The input vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer:
          1. Extract a block of 20 features from x.
          2. For each of the 10 qubits, apply an RX rotation with angle = scaling_factor * x[20*l + j]
             followed by an RY rotation with angle = scaling_factor * x[20*l + j + 10].
          3. Apply a ring entanglement by connecting each qubit j with qubit (j+1) mod n_qubits using CZ gates.
          4. Apply a star entanglement by connecting the central qubit (qubit 0) with all other qubits using CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization to ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Data embedding: apply RX and then RY rotations for each qubit
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Entanglement stage: apply hybrid entanglement (ring then star)
            # Ring entanglement: connect each qubit j with qubit (j+1) mod n_qubits
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Star entanglement: central qubit (qubit 0) entangled with all other qubits
            for qubit in range(1, self.n_qubits):
                qml.CZ(wires=[0, qubit])
