import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedIntraLayerRingEntanglementBiaxialMap(BaseFeatureMap):
    """Simplified Intra-Layer Ring Entanglement Biaxial Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The input features are uniformly divided into 4 layers, each layer containing 20 features. In each layer,
    the first 10 features determine the rotation angles for RX gates and the remaining 10 features for RY gates,
    with each rotation angle computed as π times the corresponding (normalized) feature value.
    Immediately after the rotations of each layer, a fixed intra-layer ring entanglement is applied via CZ gates
    connecting each qubit to its immediate neighbor in a closed loop (i.e., qubit j is entangled with qubit (j+1) mod 10).

    It is assumed that the input features have been pre-normalized (e.g., scaled into [0, 1]) so that multiplying
    by π yields meaningful rotation angles. This construction preserves the intrinsic PCA ordering and
    promotes effective local mixing, thereby yielding a robust quantum kernel:
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².
    
    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Scaling factor for the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, yielding 80 features overall).
    """
    
    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Simplified Intra-Layer Ring Entanglement Biaxial Map.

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
        """Construct the quantum circuit for the Simplified Intra-Layer Ring Entanglement Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x (indices 20*l to 20*l+19).
          2. For each qubit j (0 ≤ j < 10):
             - Apply an RX rotation with angle = scaling_factor * x[20*l + j].
          3. For each qubit j (0 ≤ j < 10):
             - Apply an RY rotation with angle = scaling_factor * x[20*l + j + 10].
          4. Immediately after the rotations, apply intra-layer ring entanglement by executing CZ gates
             connecting each qubit j with qubit ((j+1) mod n_qubits).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: if features are not in [0, 1], normalize them
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Apply RX rotations using the first 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            # Apply RY rotations using the next 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            # Apply ring entanglement: connect each qubit j with qubit ((j+1) mod n_qubits)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
