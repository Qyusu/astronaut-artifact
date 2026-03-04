import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Periodicity Composite Entanglement Feature Map.

    This feature map encodes an 80-dimensional input vector onto a quantum circuit with a fixed number of qubits (e.g. 10).
    The encoding uses an overlapping sliding window defined by
        s(l, j) = (3*l + j) mod 80
    to select features, and applies non-trainable linear rotations with angles scaled by normalized PCA variance factors.

    Specifically, for each layer l (with l = 0,...,num_layers-1) and for each qubit j (with j = 0,...,n_qubits-1):
      - An RX rotation is applied with angle: alpha * tilde_v * x, where tilde_v = v / max(v).
      - In even layers an RY rotation follows with angle: beta * tilde_v * x,
        while in odd layers an RZ rotation follows with angle: gamma * tilde_v * x.

    After data encoding in each layer, an entanglement block is applied:
      - If l mod 4 == 0, a full all-to-all entanglement (via CNOT gates) is applied.
      - Otherwise, a composite entanglement block is applied that includes:
            1. A nearest-neighbor ring (with periodic boundary conditions),
            2. Long-range CNOT connections (qubits separated by n_qubits//2), and
            3. A star pattern (with the hub chosen as l mod n_qubits).
    """

    def __init__(self, 
                 n_qubits: int,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 num_layers: int = 10,
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Uniform Periodicity Composite Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits; for an 80-dimensional input, typically 10.
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation (used in even layers). Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation (used in odd layers). Defaults to 1.0.
            num_layers (int, optional): Total number of layers in the circuit. Defaults to 10.
            variance_factors (np.ndarray, optional): An 80-dimensional array of PCA variance factors. 
                If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.num_layers: int = num_layers
        self.input_dim: int = 80

        # Set the PCA variance factors; default to ones if not provided
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

        # Normalize the variance factors by their maximum value
        self.normalized_variance_factors: np.ndarray = self.variance_factors / np.max(self.variance_factors)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Periodicity Composite Entanglement Feature Map.

        For each layer l = 0, ..., num_layers - 1:
          - For each qubit j (from 0 to n_qubits - 1), compute the feature index as:
                s(l, j) = (3*l + j) mod 80
          - Retrieve the feature value x[s(l,j)] and its corresponding normalized variance factor tilde_v.
          - Apply an RX rotation with angle = alpha * tilde_v * x[s(l,j)].
          - For even layers, follow with an RY rotation (angle = beta * tilde_v * x[s(l,j)]);
            for odd layers, follow with an RZ rotation (angle = gamma * tilde_v * x[s(l,j)]).

        After encoding the data for each layer, apply an entanglement block:
          - If l mod 4 == 0, apply full all-to-all entanglement via CNOT gates between every pair of qubits.
          - Otherwise, apply a composite entanglement block consisting of:
                1. A ring topology (nearest-neighbor with periodic boundary),
                2. Long-range connections (between qubits separated by n_qubits//2), and
                3. A star pattern with the hub qubit chosen as (l mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        for layer in range(self.num_layers):
            # Data re-uploading and encoding for each qubit
            for j in range(self.n_qubits):
                # Compute the feature index using the sliding window: s(l, j) = (3*layer + j) mod 80
                feature_idx: int = (3 * layer + j) % self.input_dim

                # Retrieve the feature value and its normalized PCA variance factor
                feature_value: float = x[feature_idx]
                norm_variance: float = self.normalized_variance_factors[feature_idx]

                # Apply RX rotation: angle = alpha * norm_variance * feature_value
                rx_angle: float = self.alpha * norm_variance * feature_value
                qml.RX(phi=rx_angle, wires=[j])

                # Apply secondary rotation depending on layer parity
                if layer % 2 == 0:
                    # Even layer: apply RY rotation with angle = beta * norm_variance * feature_value
                    ry_angle: float = self.beta * norm_variance * feature_value
                    qml.RY(phi=ry_angle, wires=[j])
                else:
                    # Odd layer: apply RZ rotation with angle = gamma * norm_variance * feature_value
                    rz_angle: float = self.gamma * norm_variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[j])
            
            # Apply the entanglement block for the current layer
            if layer % 4 == 0:
                # Full all-to-all entanglement: apply CNOT between every distinct pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block

                # 1. Nearest-neighbor ring (with periodic boundary conditions)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range entanglement: connect qubits separated by n_qubits // 2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])

                # 3. Star entanglement: choose a hub qubit based on the current layer index
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
