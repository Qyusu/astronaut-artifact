import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedPairwiseEntanglementBiaxialMap(BaseFeatureMap):
    """Interleaved Pairwise Entanglement Biaxial Map.

    This feature map embeds an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers (each containing 20 features).
    In each layer, the encoding process is as follows:
      1. Each qubit is rotated with an RX gate using an angle equal to π times the corresponding feature from
         the first half of the layer (features 20*l to 20*l+9 for layer l).
      2. A targeted pairwise entanglement is applied via CZ gates on fixed adjacent qubit pairs; specifically,
         CZ gates are applied on qubit pairs (q0,q1), (q2,q3), (q4,q5), (q6,q7), and (q8,q9).
      3. Each qubit is then rotated with an RY gate using an angle equal to π times the corresponding feature from
         the second half of the layer (features 20*l+10 to 20*l+19).

    This non-trainable, linear encoding operation yields a quantum state that produces a kernel
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - scaling_factor (float): Scaling factor for the rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """
    
    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Interleaved Pairwise Entanglement Biaxial Map.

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
        """Construct the quantum circuit for the Interleaved Pairwise Entanglement Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x (indices 20*l to 20*l+19).
          2. For each qubit j (0 ≤ j < 10), apply an RX rotation with angle = scaling_factor * x[20*l + j].
          3. Apply pairwise entanglement by applying CZ gates on fixed adjacent pairs: for j in {0,2,4,6,8},
             apply CZ between qubit j and qubit j+1.
          4. For each qubit j (0 ≤ j < 10), apply an RY rotation with angle = scaling_factor * x[20*l + 10 + j].

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 * 2) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: Ensure features are in [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Stage 1: Apply RX rotations using the first 10 features
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Stage 2: Apply pairwise entanglement via CZ gates on adjacent pairs (q0,q1), (q2,q3), etc.
            for p in [0, 2, 4, 6, 8]:
                qml.CZ(wires=[p, p+1])
            
            # Stage 3: Apply RY rotations using the second 10 features
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
