import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridAdaptiveStarRingFeatureMap(BaseFeatureMap):
    """Hybrid Adaptive Star-Ring Feature Map.

    This feature map partitions an 80-dimensional input into 8 blocks (layers) of 10 features each and processes
    them sequentially on a 10-qubit register. In every layer, the features are linearly embedded onto the qubits
    via R_y rotations, where each rotation angle is set to 2π times the corresponding normalized feature value.
    To capture both local and global correlations, a two-step entanglement process is applied:
      1. A ring entanglement using nearest-neighbor controlled-phase (CZ) gates arranged in a cyclic manner
         to capture local feature interactions.
      2. A star entanglement where a hub qubit (selected in a round-robin fashion) is entangled with all other
         qubits, thus incorporating global interactions.

    The overall circuit is given by:
      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_star^(l) U_ring^(l) ( ⨂ⱼ₌₁¹⁰ R_y(2π · x_{P(l,j)}) ) ] |0⟩,
    where the mapping P(l, j) is assumed to be sequential (i.e., P(l, j) = l * n_qubits + j).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Hybrid Adaptive Star-Ring Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_layers (int, optional): Number of layers (blocks) to partition the input features. Default is 8,
                                      implying n_qubits * n_layers = 80 total features.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = self.n_qubits * self.n_layers  # Typically 80 features for default settings

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Adaptive Star-Ring Feature Map.

        The input vector x is assumed to be of shape (total_features,). For each layer:
          - Each qubit is rotated using an R_y gate with an angle = 2π * x[i] (linear embedding).
          - A ring entanglement is applied using CZ gates between successive qubits, with a closed loop
            (the last qubit connected back to the first).
          - A star entanglement is applied by selecting a hub qubit (layer mod n_qubits) and entangling it
            with every other qubit using CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        # Process each layer (block) sequentially
        for layer in range(self.n_layers):
            # Apply R_y rotations for each qubit in the current layer using the corresponding feature value
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit  # Mapping P(l,j) = l * n_qubits + j
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)

            # Ring entanglement: Apply CZ gates between neighboring qubits (cyclic)
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Star entanglement: Select a hub qubit in a round-robin manner and entangle it with all other qubits
            hub = layer % self.n_qubits
            for qubit in range(self.n_qubits):
                if qubit != hub:
                    qml.CZ(wires=[hub, qubit])
