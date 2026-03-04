import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Global Emphasis with Uniform Raw Scaling Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced feature vector onto a fixed number of qubits (e.g. 10) via an overlapping sliding window mechanism.
    The encoding index is defined as:
        s(l, j) = (3*l + j) mod 80
    ensuring that each feature is redundantly re-uploaded across multiple layers.

    In each layer, a pair of linear rotations is applied:
      - Every qubit receives an RX rotation with angle = (α * v * x) mod 2π,
      - For even layers, a subsequent RY rotation is applied with angle = (β * v * x) mod 2π,
      - For odd layers, a subsequent RZ rotation is applied with angle = (γ * v * x) mod 2π,
    where v is the raw PCA variance factor and x is the feature value.

    After the rotations in each layer, an entanglement block is applied:
      - If l mod 4 == 0: full all-to-all entanglement is performed using CNOT gates between every pair of qubits,
      - Otherwise, a composite entanglement block is applied including:
          1. A nearest-neighbor ring (with periodic boundaries),
          2. Long-range connections (connecting qubits separated by n_qubits//2), and
          3. Star connectivity, where the hub qubit is chosen as (l mod n_qubits).

    The fixed 12-layer structure balances circuit depth and global connectivity, thereby enhancing the discriminative power of the QSVM kernel.
    """

    def __init__(self,
                 n_qubits: int,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 num_layers: int = 12,
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Global Emphasis with Uniform Raw Scaling Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically 10 qubits are used.
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation used in even layers. Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation used in odd layers. Defaults to 1.0.
            num_layers (int, optional): Total number of layers. Fixed to 12 by default. Defaults to 12.
            variance_factors (np.ndarray, optional): An 80-dimensional array of raw PCA variance factors.
                                                 If not provided, defaults to an array of ones.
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
        """Construct the quantum circuit for the Global Emphasis with Uniform Raw Scaling Feature Map.

        For each layer l (0 <= l < num_layers) and each qubit j (0 <= j < n_qubits):
          - Compute the feature index: feature_idx = (3*l + j) mod 80.
          - Retrieve the feature value x[feature_idx] and its corresponding variance factor.
          - Apply an RX rotation with angle = (α * variance * x[feature_idx]) mod 2π on qubit j.
          - Then, for even layers, apply an RY rotation with angle = (β * variance * x[feature_idx]) mod 2π;
            for odd layers, apply an RZ rotation with angle = (γ * variance * x[feature_idx]) mod 2π.

        After the rotations, an entanglement block U_ent^(l) is applied:
          - If l mod 4 == 0: perform full all-to-all entanglement via CNOT gates between every pair of qubits.
          - Otherwise, execute a composite entanglement block comprising:
              1. A nearest-neighbor ring (with periodic boundaries),
              2. Long-range connections (connecting qubits separated by n_qubits//2), and
              3. Star connectivity using qubit (l mod n_qubits) as the hub.

        Args:
            x (np.ndarray): An 80-dimensional input data vector (PCA-reduced features).
        """
        for layer in range(self.num_layers):
            # Data encoding: apply rotations based on sliding window mapping
            for j in range(self.n_qubits):
                # Compute the index using overlapping sliding window: s(l,j) = (3*l + j) mod 80
                feature_idx: int = (3 * layer + j) % self.input_dim
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Compute RX rotation angle and apply modulo 2π to constrain the angle
                rx_angle: float = (self.alpha * variance * feature_value) % (2 * np.pi)
                qml.RX(phi=rx_angle, wires=[j])

                # Apply secondary rotation depending on the layer parity
                if layer % 2 == 0:
                    # Even layer: apply RY
                    ry_angle: float = (self.beta * variance * feature_value) % (2 * np.pi)
                    qml.RY(phi=ry_angle, wires=[j])
                else:
                    # Odd layer: apply RZ
                    rz_angle: float = (self.gamma * variance * feature_value) % (2 * np.pi)
                    qml.RZ(phi=rz_angle, wires=[j])

            # Entanglement block
            if layer % 4 == 0:
                # Full all-to-all entanglement: apply CNOT between every unique pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring (with periodic boundary conditions)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range connections: connect qubits separated by n_qubits // 2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])

                # 3. Star connectivity: designate a hub qubit (l mod n_qubits) and connect it to all other qubits
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
