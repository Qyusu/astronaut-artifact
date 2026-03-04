import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedIntraLayerEntanglementBiaxialMap(BaseFeatureMap):
    """Interleaved Intra-Layer Entanglement Biaxial Map.

    This feature map encodes an 80-dimensional input (post-PCA) into a quantum circuit on a 10-qubit system.
    The 80 features are uniformly divided into 4 layers (each with 20 features).
    In each layer, the encoding is performed in two sequential stages with interleaved entanglement:
      Stage 1: For each qubit, apply an RX rotation with an angle equal to π times the corresponding feature
               from the first 10 features of the layer. Immediately afterward, apply a ring entanglement
               operation (E_ring1) by connecting each qubit j with qubit (j+1) mod 10 via a CZ gate.
      Stage 2: Then, for each qubit, apply an RY rotation with an angle equal to π times the corresponding feature
               from the next 10 features of the layer. Immediately afterward, apply a second ring entanglement
               operation (E_ring2) in the same manner.

    This interleaved structure reinforces local correlations and ensures that both halves of the feature set
    contribute effectively to the final quantum state, leading to a quantum kernel defined by
        K(x, x') = |⟨Φ(x)|Φ(x')⟩|².
    
    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - scaling_factor (float): Scaling factor for the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Interleaved Intra-Layer Entanglement Biaxial Map.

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
        """Construct the quantum circuit for the Interleaved Intra-Layer Entanglement Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x, where the first 10 features are used for RX rotations
             and the next 10 for RY rotations.
          2. Stage 1:
             - For each qubit j (0 ≤ j < 10), apply an RX rotation with angle = scaling_factor * x[20*l + j].
             - Immediately apply ring entanglement E_ring1 by applying, for each qubit j, a CZ gate between qubit j
               and qubit ((j + 1) mod n_qubits).
          3. Stage 2:
             - For each qubit j, apply an RY rotation with angle = scaling_factor * x[20*l + j + 10].
             - Immediately apply a second ring entanglement E_ring2 in the same manner as above.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Stage 1: Apply RX rotations
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            # Stage 1: Apply first ring entanglement (E_ring1)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            # Stage 2: Apply RY rotations
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            # Stage 2: Apply second ring entanglement (E_ring2)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
