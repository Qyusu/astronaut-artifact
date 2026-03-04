import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ModuloWrappedCompositeEntanglementMap(BaseFeatureMap):
    """
    Modulo-Wrapped Composite Entanglement Map

    This feature map encodes an 80-dimensional input vector onto a 10-qubit system using an overlapping
    sliding window defined by s(l, j) = (3*l + j) mod 80. This ensures that every feature is repeatedly
    re-uploaded without reordering qubits. The rotation encoding employs a strictly linear and non-trainable
    scheme:
      - For even layers: an RX gate is applied followed by an RY gate.
      - For odd layers: an RX gate is applied followed by an RZ gate.

    Each rotation angle is computed as the product of the raw feature value and its corresponding unnormalized
    PCA variance factor, scaled by fixed constants (s_α, s_β, s_γ), and then wrapped using modulo 2π to
    confine the angles within the [0, 2π) interval.

    The entanglement mechanism is composite:
      - Every 4th layer (l mod 4 == 0): full all-to-all connectivity is applied via CNOT gates between every
        pair of qubits, ensuring robust global mixing.
      - Other layers: a composite entanglement block is applied, consisting of:
            a) A nearest-neighbor ring (with periodic boundary conditions),
            b) Long-range connections (linking qubits separated by n_qubits/2), and
            c) A star (hub-based) connectivity using qubit 0 as the hub.

    Args:
        BaseFeatureMap: Base class for feature maps.
    """

    def __init__(
        self,
        n_qubits: int,
        s_alpha: float = 1.0,  # Scaling constant for RX rotations
        s_beta: float = 1.0,   # Scaling constant for RY rotations (even layers)
        s_gamma: float = 1.0,  # Scaling constant for RZ rotations (odd layers)
        num_layers: int = 10,
        variance_factors: np.ndarray = None
    ) -> None:
        """Initialize the Modulo-Wrapped Composite Entanglement Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for mapping 80-dimensional input).
            s_alpha (float, optional): Scaling constant for RX rotation. Defaults to 1.0.
            s_beta (float, optional): Scaling constant for RY rotation in even layers. Defaults to 1.0.
            s_gamma (float, optional): Scaling constant for RZ rotation in odd layers. Defaults to 1.0.
            num_layers (int, optional): Number of layers in the circuit. Defaults to 10.
            variance_factors (np.ndarray, optional): An 80-dimensional array of unnormalized PCA variance factors.
                                                     If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.s_alpha: float = s_alpha
        self.s_beta: float = s_beta
        self.s_gamma: float = s_gamma
        self.num_layers: int = num_layers
        self.input_dim: int = 80  # Fixed input dimensionality

        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Modulo-Wrapped Composite Entanglement Map.

        For each layer l (0 <= l < num_layers) and each qubit j (0 <= j < n_qubits):
          - Compute the feature index as: feature_idx = (3*l + j) mod 80.
          - For even layers:
                * Compute the RX rotation angle as (s_alpha * variance * x) mod 2π and apply qml.RX.
                * Compute the RY rotation angle as (s_beta  * variance * x) mod 2π and apply qml.RY.
          - For odd layers:
                * Compute the RX rotation angle as (s_alpha * variance * x) mod 2π and apply qml.RX.
                * Compute the RZ rotation angle as (s_gamma * variance * x) mod 2π and apply qml.RZ.

        After the data encoding, an entanglement block is applied:
          - If l mod 4 == 0: Full all-to-all connectivity is implemented using CNOT gates between every pair
            of qubits.
          - Otherwise: a composite entanglement block is applied comprising:
                a) Nearest-neighbor ring connectivity (with periodic boundary conditions),
                b) Long-range connections (linking qubits separated by n_qubits/2), and
                c) Star entanglement using qubit 0 as the hub.

        Args:
            x (np.ndarray): An 80-dimensional input feature vector (PCA-reduced features).
        """
        for layer in range(self.num_layers):
            # Data encoding using the overlapping sliding window: feature index = (3*layer + j) mod 80
            for j in range(self.n_qubits):
                feature_idx: int = (3 * layer + j) % self.input_dim
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Calculate rotation angles with modulo wrapping to keep them in [0, 2π)
                angle_rx: float = np.mod(self.s_alpha * variance * feature_value, 2 * np.pi)

                if layer % 2 == 0:
                    # Even layer: apply RX then RY
                    angle_ry: float = np.mod(self.s_beta * variance * feature_value, 2 * np.pi)
                    qml.RX(phi=angle_rx, wires=[j])
                    qml.RY(phi=angle_ry, wires=[j])
                else:
                    # Odd layer: apply RX then RZ
                    angle_rz: float = np.mod(self.s_gamma * variance * feature_value, 2 * np.pi)
                    qml.RX(phi=angle_rx, wires=[j])
                    qml.RZ(phi=angle_rz, wires=[j])
            
            # Entanglement block
            if layer % 4 == 0:
                # Full all-to-all connectivity: apply CNOT between every distinct pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring connectivity (with periodic boundaries)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])
                
                # 2. Long-range connections: connect qubit i with qubit (i + n_qubits/2) mod n_qubits
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = (i + half) % self.n_qubits
                    qml.CNOT(wires=[i, target])
                
                # 3. Star entanglement: choose qubit 0 as hub and entangle with all other qubits
                for i in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, i])
