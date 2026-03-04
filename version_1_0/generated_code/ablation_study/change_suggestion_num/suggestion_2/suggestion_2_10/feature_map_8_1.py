import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Variance-Preserved Fixed Ordering Composite Map with Optimized Scaling.

    This feature map encodes an 80-dimensional PCA-reduced feature vector (with its raw, unnormalized variance factors)
    onto a fixed set of qubits (e.g. 10) using an overlapping sliding window mapping given by:
        s(l, j) = (3*l + j) mod 80
    For each layer l and qubit j:
      - The feature value and corresponding variance factor are used to compute rotation angles as the product of the raw value and
        variance scaled by pre-optimized constants and wrapped modulo 2π.
      - In even layers, the encoding applies a R_y rotation (angle = (s_beta * variance * x) mod 2π), followed by a R_x
        rotation (angle = (s_alpha * variance * x) mod 2π).
      - In odd layers, the encoding applies a R_z rotation (angle = (s_gamma * variance * x) mod 2π), followed by a R_x
        rotation (angle = (s_alpha * variance * x) mod 2π).
    After the rotations in each layer, an entanglement block U_ent^(l) is applied:
      - If l mod 4 == 0, full all-to-all entanglement is performed using CNOT gates between every pair of qubits.
      - Otherwise, a composite entanglement block is executed that comprises:
          1. A nearest-neighbor ring (with periodic boundaries),
          2. Long-range connections (linking qubits separated by n_qubits//2), and
          3. Star connectivity using the hub qubit defined by (l mod n_qubits).
    This fixed 12-layer structure and composite entanglement protocol are designed to balance local feature encoding with
    robust global state mixing, ultimately enhancing the QSVM kernel's discriminative power under realistic NISQ conditions.
    """

    def __init__(self,
                 n_qubits: int,
                 s_alpha: float = 1.0,
                 s_beta: float = 1.0,
                 s_gamma: float = 1.0,
                 num_layers: int = 12,
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Variance-Preserved Fixed Ordering Composite Map with Optimized Scaling.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically 10 qubits are used.
            s_alpha (float, optional): Scaling constant for the RX rotation. Defaults to 1.0.
            s_beta (float, optional): Scaling constant for the RY rotation in even layers. Defaults to 1.0.
            s_gamma (float, optional): Scaling constant for the RZ rotation in odd layers. Defaults to 1.0.
            num_layers (int, optional): Total number of layers. Fixed to 12 by default. Defaults to 12.
            variance_factors (np.ndarray, optional): An 80-dimensional array of raw PCA variance factors.
                                                 If not provided, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.s_alpha: float = s_alpha
        self.s_beta: float = s_beta
        self.s_gamma: float = s_gamma
        self.num_layers: int = num_layers
        self.input_dim: int = 80

        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Preserved Fixed Ordering Composite Map with Optimized Scaling.

        For each layer l (0 <= l < num_layers) and each qubit j (0 <= j < n_qubits):
          - Compute the feature index: feature_idx = (3*l + j) mod 80.
          - Retrieve the feature value x[feature_idx] and its corresponding unnormalized variance factor.
          - In even layers:
                 apply a R_y rotation with angle = (s_beta * v * x) mod 2π,
                 then a R_x rotation with angle = (s_alpha * v * x) mod 2π;
            In odd layers:
                 apply a R_z rotation with angle = (s_gamma * v * x) mod 2π,
                 then a R_x rotation with angle = (s_alpha * v * x) mod 2π.
        After the rotations, apply an entanglement block U_ent^(l):
          - If l mod 4 == 0: perform full all-to-all entanglement via CNOT gates among every pair of qubits.
          - Otherwise, execute a composite entanglement block comprising:
              1. A nearest-neighbor ring (with periodic boundaries),
              2. Long-range connections (connecting qubits separated by n_qubits//2),
              3. Star connectivity using the hub qubit (l mod n_qubits).

        Args:
            x (np.ndarray): An 80-dimensional input data vector (PCA-reduced features).
        """
        for layer in range(self.num_layers):
            # Data encoding: apply rotations based on sliding window mapping
            for j in range(self.n_qubits):
                # Compute the index: s(l, j) = (3*l + j) mod 80
                feature_idx: int = (3 * layer + j) % self.input_dim
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]
                
                if layer % 2 == 0:
                    # Even layer: apply R_y then R_x
                    angle_ry: float = (self.s_beta * variance * feature_value) % (2 * np.pi)
                    qml.RY(phi=angle_ry, wires=[j])
                    angle_rx: float = (self.s_alpha * variance * feature_value) % (2 * np.pi)
                    qml.RX(phi=angle_rx, wires=[j])
                else:
                    # Odd layer: apply R_z then R_x
                    angle_rz: float = (self.s_gamma * variance * feature_value) % (2 * np.pi)
                    qml.RZ(phi=angle_rz, wires=[j])
                    angle_rx: float = (self.s_alpha * variance * feature_value) % (2 * np.pi)
                    qml.RX(phi=angle_rx, wires=[j])

            # Entanglement block for the current layer
            if layer % 4 == 0:
                # Full all-to-all entanglement: apply CNOT between every pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring (with periodic boundaries)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range connections: connect qubits separated by n_qubits//2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])

                # 3. Star connectivity: choose hub qubit as (layer mod n_qubits) and connect it to all others
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
