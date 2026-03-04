import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithChainAndSparseInterLayerCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Chain and Sparse Inter-Layer CZ Entanglement.

    This feature map encodes an 80-dimensional input into a quantum circuit on a 10-qubit system by uniformly
    partitioning the input into 4 layers (each with 20 features). In each layer, every qubit undergoes two sequential
    rotations:
      1. An RX rotation with an angle equal to s * feature, where the feature is taken from the first 10 elements
         of the layer.
      2. An RY rotation with an angle equal to s * feature, where the feature is taken from the next 10 elements
         of the layer.
    Here, s is a fixed scaling factor (by default π). The features are assumed to be preprocessed and normalized.

    Within each layer, a chain entanglement is applied using CZ gates between adjacent qubits (from qubit 0 to qubit 8),
    forming a linear chain that induces local correlations. In addition, to enable global feature mixing, a sparse
    inter-layer entanglement stage is incorporated. This stage connects representative qubits from consecutive layers.
    For instance, the representative qubit for layer l is chosen as (l mod n_qubits), and a CZ gate is applied between
    the representative qubits of layer l and layer l+1 (for l = 0, 1, 2).

    The overall unitary is given by:
      U(x) = E_{inter} * \bigotimes_{l=0}^{3} [ E_{chain}^{(l)} * \bigotimes_{j=0}^{9} ( R_y(s * x_{20l+j+10}) 
              R_x(s * x_{20l+j}) ) ],
    where
      E_{chain}^{(l)} = \prod_{j=0}^{8} CZ(q_{j}, q_{j+1})  (applied within the l-th layer) and
      E_{inter} = \prod_{l=0}^{2} CZ(rep(l), rep(l+1)) with rep(l) = l mod n_qubits.

    The corresponding quantum kernel is defined as:
      K(x,x') = |⟨Φ(x)|Φ(x')⟩|^2.

    Hyperparameters:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        scaling_factor (float): Fixed scaling factor for rotation angles (default: π).
        num_layers (int): Number of layers (default: 4, yielding 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Chain and Sparse Inter-Layer CZ Entanglement.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        If the features are not normalized to [0,1], a normalization step will be applied.

        For each layer l (l = 0,...,3):
          1. Extract the block of 20 features corresponding to layer l.
          2. Apply RX rotations on each qubit using the first 10 features of the block.
          3. Apply RY rotations on each qubit using the next 10 features of the block.
          4. Apply chain entanglement within the layer by applying CZ gates between adjacent qubits (0-1, 1-2, ..., 8-9).
          5. If not the last layer, apply sparse inter-layer entanglement by connecting a representative qubit of the current layer
             with that of the next layer. Here, the representative qubit for layer l is chosen as (l mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Normalize x to [0,1] if necessary
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2

            # Apply RX and RY rotations on each qubit in the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])

                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

            # Apply chain entanglement within the layer using CZ gates between adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CZ(wires=[j, j + 1])

            # Apply sparse inter-layer entanglement if not the last layer
            if layer < self.num_layers - 1:
                rep_current = layer % self.n_qubits
                rep_next = (layer + 1) % self.n_qubits
                qml.CZ(wires=[rep_current, rep_next])
