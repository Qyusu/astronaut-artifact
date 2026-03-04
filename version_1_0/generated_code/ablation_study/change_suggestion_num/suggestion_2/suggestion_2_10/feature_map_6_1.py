import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Simplified PCA-Scaled Composite Entanglement Map.

    This feature map encodes an 80-dimensional input onto 10 qubits using an overlapping sliding window approach.
    For each layer l (from 0 to num_layers-1), 10 consecutive features are selected according to
        s(l,j) = (3*l + j) mod 80,  for j in [0, 9].
    The encoding uses non-trainable linear rotations scaled by precomputed PCA variance factors:
      - Every qubit first receives an RX rotation with angle = alpha * v * x, where v is the PCA variance
        corresponding to the input feature x.
      - In even layers, an RY rotation follows with angle = beta * v * x.
      - In odd layers, an RZ rotation follows with angle = gamma * v * x.

    The entanglement block is composite:
      - In layers where l mod 4 == 0, a full all-to-all entanglement is applied via CNOT gates between every pair.
      - In all other layers, a composite entanglement block is applied consisting of:
            1. A nearest-neighbor ring (with periodic boundary conditions),
            2. Long-range entanglement connecting qubits separated by n_qubits//2,
            3. A star entanglement pattern with a hub qubit chosen as (l mod n_qubits).
    """

    def __init__(self, 
                 n_qubits: int,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 num_layers: int = 10,
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Simplified PCA-Scaled Composite Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits; for an 80-dimensional input, it should be 10.
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation (used in even layers). Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation (used in odd layers). Defaults to 1.0.
            num_layers (int, optional): Total number of layers in the circuit. Defaults to 10.
            variance_factors (np.ndarray, optional): An 80-dimensional array of PCA variance factors. If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.num_layers: int = num_layers
        self.input_dim: int = 80

        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Simplified PCA-Scaled Composite Entanglement Map.

        For each layer l = 0, ..., num_layers-1:
          - For each qubit j (from 0 to n_qubits-1), compute the feature index using:
                s(l, j) = (3*l + j) mod 80
          - Retrieve the feature value x[s(l,j)] and its corresponding PCA variance factor.
          - Apply an RX rotation with angle = alpha * v * x on the j-th qubit.
          - Additionally, apply:
                * An RY rotation with angle = beta * v * x on even layers, or
                * An RZ rotation with angle = gamma * v * x on odd layers.

        After encoding the data, apply an entanglement block:
          - If l mod 4 == 0, apply full all-to-all entanglement via CNOT gates between every pair of distinct qubits.
          - Otherwise, apply a composite entanglement block consisting of:
                1. A nearest-neighbor ring with periodic boundary conditions,
                2. Long-range CNOT connections between qubits separated by n_qubits//2,
                3. A star entanglement pattern with a hub qubit chosen as (l mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        for layer in range(self.num_layers):
            # Data encoding: for each qubit j
            for j in range(self.n_qubits):
                # Compute the feature index: s(l, j) = (3*layer + j) mod 80
                feature_idx: int = (3 * layer + j) % self.input_dim

                # Retrieve feature value and PCA variance factor
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Apply RX rotation with angle scaled by alpha
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[j])

                # Apply secondary rotation depending on layer parity
                if layer % 2 == 0:
                    # Even layer: apply RY rotation scaled by beta
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[j])
                else:
                    # Odd layer: apply RZ rotation scaled by gamma
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[j])
            
            # Entanglement stage
            if layer % 4 == 0:
                # Full all-to-all entanglement: apply CNOT between every pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring (with periodic boundary conditions)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range connections: connect qubits separated by n_qubits//2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])

                # 3. Star entanglement: choose a hub qubit based on the current layer
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
