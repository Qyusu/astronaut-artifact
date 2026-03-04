import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Multi-Window Overlap with Periodic All-to-All Entanglement Map.

    This feature map partitions an 80-dimensional input (after PCA reduction) using an overlapping sliding
    window mechanism with a window size of 10 and a step size of 3. The feature index is defined by:
      s(l, j) = (3*l + j) mod 80
    ensuring that each block of features is re-uploaded multiple times onto the 10 qubits.

    Encoding is performed as follows:
      - For every layer l (0 <= l < L) and each qubit j (0 <= j < n_qubits):
          * An RX rotation is applied with an angle of: alpha * v[idx] * x[idx], where idx = s(l,j).
          * For even-indexed layers (l even), a subsequent RY rotation is applied with an angle of: beta * v[idx] * x[idx].
          * For odd-indexed layers (l odd), a subsequent RZ rotation is applied with an angle of: gamma * v[idx] * x[idx].

    The entanglement stage is defined in two tiers:
      - If l mod 4 == 0, an all-to-all entanglement circuit is applied, creating full connectivity among all 10 qubits.
      - Otherwise, a composite entanglement block is used, composed of:
          1. A nearest-neighbor ring of CNOT gates (with periodic boundary conditions).
          2. Additional long-range CNOT connections between qubits separated by n_qubits//2.
          3. A star (hub-based) entanglement pattern, where the hub qubit is rotated across layers with hub = (l mod n_qubits).

    All rotation angles are computed as linear functions of the input feature value x and a corresponding fixed PCA
    variance factor v, leading to a strictly non-trainable encoding scheme.
    """

    def __init__(self, n_qubits: int, 
                 alpha: float = 1.0, 
                 beta: float = 1.0, 
                 gamma: float = 1.0, 
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Multi-Window Overlap with Periodic All-to-All Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation (used in even layers). Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation (used in odd layers). Defaults to 1.0.
            variance_factors (np.ndarray, optional): Fixed PCA variance factors for each of the 80 features.
                If None, an array of ones is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

        # The input dimension is fixed to 80 after PCA reduction
        self.input_dim: int = 80
        
        # Parameters for the overlapping sliding window
        self.window_size: int = n_qubits  # window covers exactly the n_qubits (i.e. 10 features per layer)
        self.step: int = 3              # reduced step size

        # Compute the number of layers using the standard sliding window formula
        # Note: This uses non-wrapping windowing. However, the feature index uses modulo operation, ensuring periodicity.
        self.num_layers: int = ((self.input_dim - self.window_size) // self.step) + 1

        # Set PCA variance factors; if not provided, default to an array of ones of length 80.
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Multi-Window Overlap with Periodic All-to-All Entanglement Map.

        For each layer l (0 <= l < num_layers):
          - For each qubit j, the feature index is computed as: idx = (3*l + j) mod 80.
          - An RX rotation is applied on qubit j with angle = alpha * v[idx] * x[idx].
          - For even layers: an RY rotation is applied with angle = beta * v[idx] * x[idx].
            For odd layers: an RZ rotation is applied with angle = gamma * v[idx] * x[idx].

        Entanglement Stage:
          - If l mod 4 == 0, apply an all-to-all entanglement circuit connecting all qubit pairs with CNOT gates.
          - Otherwise, apply a composite entanglement circuit composed of:
              1. A ring of nearest-neighbor CNOT gates.
              2. Long-range CNOT connections between qubits separated by n_qubits//2.
              3. A star entanglement patterned by selecting a hub qubit determined by (l mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        for layer in range(self.num_layers):
            # Data encoding stage
            for qubit in range(self.n_qubits):
                # Compute feature index using modulo to ensure periodicity
                idx: int = (self.step * layer + qubit) % self.input_dim
                feature_value: float = x[idx]
                variance: float = self.variance_factors[idx]

                # Apply RX rotation for all layers
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[qubit])

                # For even layers apply RY, for odd layers apply RZ
                if layer % 2 == 0:
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[qubit])
                else:
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[qubit])

            # Entanglement stage
            if layer % 4 == 0:
                # All-to-all entanglement: apply CNOT between every pair of distinct qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, j])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring entanglement
                for i in range(self.n_qubits):
                    next_wire: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_wire])

                # 2. Additional long-range entanglement connections
                half: int = self.n_qubits // 2
                for i in range(half):
                    target_wire: int = i + half
                    qml.CNOT(wires=[i, target_wire])

                # 3. Star (hub-based) entanglement
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
