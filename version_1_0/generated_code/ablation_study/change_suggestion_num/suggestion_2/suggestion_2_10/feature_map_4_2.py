import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Multi-Scale Sliding Windows with Periodic All-to-All Entanglement Map.

    This feature map re-uploads an 80-dimensional input (after PCA reduction) using variable sliding
    window parameters and adaptive entanglement blocks. For each layer l, a window of features is mapped
    onto the qubits using a modulo addressing scheme:
      - If l is even, the feature index is computed as s(l, j) = (3*l + j) mod 80 (with a step size of 3).
      - If l is odd, the feature index is computed as s(l, j) = (5*l + j) mod 80 (with a step size of 5).

    The rotation encoding for each qubit j in layer l is as follows:
      - A RX rotation is applied with angle = alpha * v[idx] * x[idx] for all layers.
      - Additionally, for even layers a RY rotation is applied with angle = beta * v[idx] * x[idx],
        while for odd layers a RZ rotation is applied with angle = gamma * v[idx] * x[idx].
        (Here, v represents fixed PCA variance factors.)

    The entanglement stage is adaptive across layers:
      - Every third layer (i.e. when l mod 3 == 0) employs a full all-to-all entanglement block, where a
        CNOT gate is applied between every pair of distinct qubits.
      - In other layers, a composite entanglement block is used, consisting of:
          1. A nearest-neighbor ring of CNOT gates (with periodic boundary conditions).
          2. Long-range CNOT connections between qubits separated by n_qubits//2.
          3. A star (hub-based) entanglement pattern, using a hub qubit determined by (l mod n_qubits).

    This non-trainable encoding strategy is designed to capture complementary inter-feature correlations at different
    scales, balancing global connectivity with circuit depth considerations for NISQ hardware.
    """

    def __init__(self, 
                 n_qubits: int,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 num_layers: int = 10,
                 variance_factors: np.ndarray = None,
                 step_even: int = 3,
                 step_odd: int = 5) -> None:
        """Initialize the Adaptive Multi-Scale Sliding Windows with Periodic All-to-All Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation (applied on even layers). Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation (applied on odd layers). Defaults to 1.0.
            num_layers (int, optional): Total number of layers to apply. Defaults to 10.
            variance_factors (np.ndarray, optional): Fixed PCA variance factors for each of the 80 features.
                If None, an array of ones is used. Defaults to None.
            step_even (int, optional): Step size for even layers. Defaults to 3.
            step_odd (int, optional): Step size for odd layers. Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.num_layers: int = num_layers
        
        # Input dimension is fixed to 80 after PCA reduction
        self.input_dim: int = 80
        
        # Window size equals to the number of qubits (i.e. features per layer)
        self.window_size: int = n_qubits
        
        # Step sizes for sliding windows in even and odd layers
        self.step_even: int = step_even
        self.step_odd: int = step_odd
        
        # Set PCA variance factors; if not provided, default to an array of ones of length 80
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive Multi-Scale Sliding Windows with Periodic All-to-All Entanglement Map.

        For each layer l from 0 to num_layers-1:
          - For each qubit j, determine the feature index using:
                s(l, j) = (step_even * l + j) mod 80 for even layers
                s(l, j) = (step_odd * l + j) mod 80 for odd layers
          - Apply a RX rotation on qubit j with angle = alpha * v[idx] * x[idx].
          - For even layers, apply a RY rotation with angle = beta * v[idx] * x[idx].
            For odd layers, apply a RZ rotation with angle = gamma * v[idx] * x[idx].

        Then, apply the entanglement stage for the layer:
          - If l mod 3 == 0, apply all-to-all entanglement (CNOT between every pair of distinct qubits).
          - Otherwise, apply a composite entanglement block composed of:
              1. A nearest-neighbor ring of CNOT gates.
              2. Long-range CNOT connections between qubits separated by n_qubits//2.
              3. A star (hub-based) entanglement pattern using a hub qubit determined by (l mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        for layer in range(self.num_layers):
            # Data Encoding Stage
            for qubit in range(self.n_qubits):
                # Determine feature index based on layer parity
                if layer % 2 == 0:
                    # Even layer: use step_even
                    idx: int = (self.step_even * layer + qubit) % self.input_dim
                else:
                    # Odd layer: use step_odd
                    idx: int = (self.step_odd * layer + qubit) % self.input_dim

                feature_value: float = x[idx]
                variance: float = self.variance_factors[idx]

                # Apply RX rotation for all layers
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[qubit])

                # Apply additional rotation based on layer parity
                if layer % 2 == 0:
                    # Even layer: apply RY rotation
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[qubit])
                else:
                    # Odd layer: apply RZ rotation
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[qubit])

            # Entanglement Stage
            if layer % 3 == 0:
                # Full all-to-all entanglement: apply CNOT between every pair of distinct qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, j])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring
                for i in range(self.n_qubits):
                    next_wire: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_wire])

                # 2. Long-range connections
                half: int = self.n_qubits // 2
                for i in range(half):
                    target_wire: int = i + half
                    qml.CNOT(wires=[i, target_wire])

                # 3. Star (hub-based) entanglement
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
