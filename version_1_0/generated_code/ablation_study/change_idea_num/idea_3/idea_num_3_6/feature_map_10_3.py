import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedSplitRotationInterleavedBiaxialMap(BaseFeatureMap):
    """Optimized Split-Rotation Interleaved Biaxial Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers, with each layer containing 20 features.
    In each layer the first 10 features are used for a split Rx rotation stage, while the remaining 10 features
    are used for Ry rotations.

    The split Rx stage is implemented in two parts:
      1. A first partial Rx rotation is applied to each qubit using a scaling factor of 0.5π and using the first 5
         features of the layer. Here, since there are 10 qubits and only 5 features, the values are assigned cyclically
         (i.e. each value is applied to two qubits).
      2. A ring entanglement is then applied within the layer using hardware-native CZ gates in a closed loop
         (each qubit j is connected to qubit (j+1) mod 10), to mix the partially encoded state.
      3. A second partial Rx rotation is applied with a scaling factor of 0.5π using the remaining 5 features
         (again, assigned cyclically) to complete the full π rotation effect.
      4. Finally, an Ry rotation is applied on each qubit using π scaling based on the second half of the layer’s
         features (features indexed 20l+10 to 20l+19).

    The overall unitary of each layer l is thus given by:
        U^(l)(x) = [⊗_{j=0}^{9} R_y(π * x_{20l+j+10})] · E_ring^(l) · [⊗_{j=0}^{9} (R_x(0.5π * a_{j}) R_x(0.5π * b_{j}))]
    where a_{j} and b_{j} denote the splitting of the first 10 features of the layer, and
        E_ring^(l) = ∏_{j=0}^{9} CZ(q_j, q_{(j+1) mod 10}).

    The quantum kernel is defined as
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
      - rx_scale (float): Scaling factor for each partial Rx rotation (default: 0.5π).
      - ry_scale (float): Scaling factor for the Ry rotations (default: π).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 4, rx_scale: float = np.pi * 0.5, ry_scale: float = np.pi) -> None:
        """Initialize the Optimized Split-Rotation Interleaved Biaxial Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
            rx_scale (float): Scaling factor for each partial Rx rotation (default: 0.5π).
            ry_scale (float): Scaling factor for the Ry rotations (default: π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.rx_scale = rx_scale
        self.ry_scale = ry_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Split-Rotation Interleaved Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract 20 features for the layer: the first 10 for Rx rotations and the last 10 for Ry rotations.
          2. Split the first 10 features into two groups of 5:
             - Group 1: features from indices 20*l to 20*l+4 (used for the first partial Rx rotation).
             - Group 2: features from indices 20*l+5 to 20*l+9 (used for the second partial Rx rotation).
             Since there are 10 qubits, each group of 5 values is repeated cyclically to cover all qubits (i.e., for qubit j, use
             the value from index (j mod 5) of the group).
          3. Apply the first partial Rx rotation on each qubit with angle = rx_scale * (corresponding group1 value).
          4. Apply intra-layer ring entanglement by executing CZ gates connecting qubit j with qubit ((j+1) mod n_qubits).
          5. Apply the second partial Rx rotation on each qubit with angle = rx_scale * (corresponding group2 value).
          6. Finally, apply an Ry rotation on each qubit with angle = ry_scale * (corresponding feature from the second half
             of the layer, indices 20*l+10 to 20*l+19).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * 20
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Normalize x to [0, 1] if necessary
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base = layer * 20
            # Split the first 10 features into two groups (each of length 5)
            group1 = x[base : base + 5]       # for the first Rx rotation
            group2 = x[base + 5 : base + 10]    # for the second Rx rotation
            # The second half (for Ry rotations) occupies the next 10 features
            ry_features = x[base + 10 : base + 20]

            # Stage 1: First partial Rx rotations
            for qubit in range(self.n_qubits):
                angle_rx1 = self.rx_scale * group1[qubit % 5]
                qml.RX(phi=angle_rx1, wires=[qubit])

            # Stage 2: Apply ring entanglement within the layer
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Stage 3: Second partial Rx rotations
            for qubit in range(self.n_qubits):
                angle_rx2 = self.rx_scale * group2[qubit % 5]
                qml.RX(phi=angle_rx2, wires=[qubit])

            # Stage 4: Ry rotations using the second half of features
            for qubit in range(self.n_qubits):
                angle_ry = self.ry_scale * ry_features[qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
