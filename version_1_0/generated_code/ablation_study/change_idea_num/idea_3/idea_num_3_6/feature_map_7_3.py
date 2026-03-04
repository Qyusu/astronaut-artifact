import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedIntraLayerEntanglementBiaxialMapWithGlobalBridge(BaseFeatureMap):
    """Interleaved Intra-Layer Entanglement Biaxial Map with Global Bridge.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 features are uniformly divided into 4 layers (each with 20 features). In each layer, a standard biaxial
    encoding is performed: every qubit (there are 10 per layer) first receives an RX rotation using an angle
    equal to π times its assigned feature from the first half of the layer, followed by an RY rotation using an
    angle equal to π times the corresponding feature from the second half.

    Immediately after the rotations within each layer, an intra-layer ring entanglement is applied by connecting
    adjacent qubits with hardware-native CZ gates in a closed-loop configuration (i.e., for each qubit j, a CZ gate
    is applied between qubit j and qubit (j+1) mod 10).

    To further promote global mixing between the layers, a global bridge entanglement is introduced between consecutive
    layers. Since the circuit operates on a single 10-qubit register, and distinct layer registers are not available, we
    simulate the intended effect by applying, at the end of each layer (except the last), an additional CZ gate between a
    designated pair of qubits. In this implementation, we choose to apply a CZ gate between qubit 0 and qubit 5 as a
    proxy for the inter-layer bridge (thus approximating the ideal CZ(q0^(l), q0^(l+1)) connection).

    The overall unitary is given by:
        U(x) = [∏_{l=0}^{3} (E_ring^(l) ⋅ (⊗_{j=0}^{9} R_y(π ⋅ x_{20l+j+10}) R_x(π ⋅ x_{20l+j})))] ⋅
               [∏_{l=0}^{2} CZ(bridge)]
    where E_ring^(l) = ∏_{j=0}^{9} CZ(q_j, q_{(j+1) mod 10}) and the bridge is implemented by CZ between qubits 0 and 5.
    The quantum kernel is then defined by
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Scaling factor for the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Interleaved Intra-Layer Entanglement Biaxial Map with Global Bridge.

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
        """Construct the quantum circuit for the Interleaved Intra-Layer Entanglement Biaxial Map with Global Bridge.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract 20 features: the first 10 are used for RX rotations and the next 10 for RY rotations.
          2. Apply, for each qubit j (0 ≤ j < 10):
             - RX rotation: angle = scaling_factor * x[20*l + j]
             - RY rotation: angle = scaling_factor * x[20*l + j + 10]
          3. Apply intra-layer ring entanglement by executing CZ gates between each qubit j and qubit ((j+1) mod n_qubits).
        After each layer (except the final one), apply a global bridge entanglement by executing a CZ gate
        between qubit 0 and qubit 5 as a proxy for linking the output of the current layer to the next.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10*2 = 20 features per layer)
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Apply RX rotations for the first 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            # Apply RY rotations for the next 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            # Apply intra-layer ring entanglement
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            # Apply inter-layer global bridge entanglement (except after the final layer)
            if layer < self.num_layers - 1:
                # Using qubits 0 and 5 as designated bridge qubits
                qml.CZ(wires=[0, 5])
