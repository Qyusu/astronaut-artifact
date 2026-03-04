import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerWiseIntraLayerRingEntanglementBiaxialMap(BaseFeatureMap):
    """Layer-wise Intra-Layer Ring Entanglement Biaxial Map.

    This feature map encodes an 80-dimensional input (post-PCA) into a quantum circuit on a 10-qubit system.
    The input is uniformly divided into 4 layers, with each layer responsible for 20 features.
    In each layer, the 10 qubits undergo two sequential rotations:
      - An RX rotation with an angle equal to π times its assigned feature from the first 10 features of the layer.
      - An RY rotation with an angle equal to π times its assigned feature from the subsequent 10 features.
    Immediately after applying the rotations for a given layer, a fixed ring entanglement is applied within that layer
    by executing CZ gates that connect qubit j with qubit (j+1) mod 10. This intra-layer entanglement mixes the
    locally embedded feature information before proceeding to the next layer, yielding a quantum kernel
        K(x, x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Scaling factor for the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Layer-wise Intra-Layer Ring Entanglement Biaxial Map.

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
        """Construct the quantum circuit for the Layer-wise Intra-Layer Ring Entanglement Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x.
          2. For each qubit j (0 ≤ j < 10):
             a. Apply an RX rotation with angle = scaling_factor * x[20*l + j].
             b. Apply an RY rotation with angle = scaling_factor * x[20*l + j + 10].
          3. Immediately after the rotations in the layer, apply intra-layer ring entanglement by
             sequentially applying CZ gates connecting each qubit j with qubit (j+1) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure the features are within [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        # Process each layer
        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Apply RX rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            # Apply RY rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            # Apply intra-layer ring entanglement using CZ gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
