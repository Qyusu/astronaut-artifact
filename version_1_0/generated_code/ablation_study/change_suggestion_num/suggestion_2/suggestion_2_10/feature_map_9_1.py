import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Soft-Clipped Scaling with Fixed Periodicity Composite Map

    This feature map encodes an 80-dimensional PCA-reduced feature vector onto a 10-qubit system using an
    overlapping sliding window mapping defined by: s(l, j) = (3*l + j) mod 80. In each layer l and for each qubit j,
    the rotation angles are computed as the product of the raw feature value, its corresponding unnormalized
    PCA variance factor, and a fixed scaling constant, after which a soft clipping function F is applied:
        F(θ) = max(-θ_max, min(θ, θ_max))
    For even layers, an RY (followed by RX) rotation sequence is applied; for odd layers, an RZ (followed by RX) 
    rotation sequence is used. 

    The entanglement scheme follows a fixed periodic schedule. Every 4th layer (l mod 4 == 0) implements full all-to-all
    connectivity using CNOT gates between every pair of qubits. Other layers apply a composite entanglement block
    that integrates a ring connectivity (nearest-neighbor with periodic boundaries), long-range connections (pairing qubits
    separated by n_qubits//2), and a star topology (using a hub qubit determined by the layer index).

    The scaling constants for the rotations (s_alpha, s_beta, s_gamma) can be pre-calibrated to device noise characteristics.
    An optional adaptive calibration scheme (e.g., via randomized compiling or shadow tomography) may be incorporated in
    future to dynamically adjust these constants without changing the core design.
    """

    def __init__(self,
                 n_qubits: int,
                 s_alpha: float = 1.0,
                 s_beta: float = 1.0,
                 s_gamma: float = 1.0,
                 num_layers: int = 10,
                 theta_max: float = np.pi,
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Soft-Clipped Scaling with Fixed Periodicity Composite Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for mapping an 80-dimensional input).
            s_alpha (float, optional): Scaling constant for the RX rotation. Defaults to 1.0.
            s_beta (float, optional): Scaling constant for the RY rotation (even layers). Defaults to 1.0.
            s_gamma (float, optional): Scaling constant for the RZ rotation (odd layers). Defaults to 1.0.
            num_layers (int, optional): Number of layers in the circuit. Defaults to 10.
            theta_max (float, optional): Maximum allowed rotation angle after soft clipping. Defaults to π.
            variance_factors (np.ndarray, optional): An 80-dimensional array of unnormalized PCA variance factors.
                                                     If not provided, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.s_alpha: float = s_alpha
        self.s_beta: float = s_beta
        self.s_gamma: float = s_gamma
        self.num_layers: int = num_layers
        self.theta_max: float = theta_max
        self.input_dim: int = 80  # Fixed input dimensionality

        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def _soft_clip(self, angle: float) -> float:
        """Apply soft clipping to the angle with bounds [-theta_max, theta_max]."""
        return float(np.clip(angle, -self.theta_max, self.theta_max))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Soft-Clipped Scaling with Fixed Periodicity Composite Map.

        For each layer l (0 <= l < num_layers) and each qubit j (0 <= j < n_qubits):
          - Compute the feature index: feature_idx = (3*l + j) mod 80.
          - For even layers (l even):
                * Compute RY angle as F( s_beta * v * x ) and apply RY rotation.
                * Compute RX angle as F( s_alpha * v * x ) and apply RX rotation.
          - For odd layers (l odd):
                * Compute RZ angle as F( s_gamma * v * x ) and apply RZ rotation.
                * Compute RX angle as F( s_alpha * v * x ) and apply RX rotation.

        After encoding the data, an entanglement block is applied:
          - If l mod 4 == 0: Apply full all-to-all connectivity using CNOT gates between every pair of qubits.
          - Otherwise: Apply a composite entanglement block consisting of a nearest-neighbor ring,
                        long-range connections, and a star topology (with a hub determined by l mod n_qubits).

        Args:
            x (np.ndarray): An 80-dimensional input feature vector (PCA-reduced features).
        """
        for layer in range(self.num_layers):
            # Data encoding: use sliding window mapping s(l, j) = (3*l + j) mod 80
            for j in range(self.n_qubits):
                feature_idx: int = (3 * layer + j) % self.input_dim
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                if layer % 2 == 0:
                    # Even layer: apply RY then RX
                    angle_ry: float = self._soft_clip(self.s_beta * variance * feature_value)
                    qml.RY(phi=angle_ry, wires=[j])
                    angle_rx: float = self._soft_clip(self.s_alpha * variance * feature_value)
                    qml.RX(phi=angle_rx, wires=[j])
                else:
                    # Odd layer: apply RZ then RX
                    angle_rz: float = self._soft_clip(self.s_gamma * variance * feature_value)
                    qml.RZ(phi=angle_rz, wires=[j])
                    angle_rx: float = self._soft_clip(self.s_alpha * variance * feature_value)
                    qml.RX(phi=angle_rx, wires=[j])
            
            # Entanglement block
            if layer % 4 == 0:
                # Full all-to-all entanglement: apply CNOT between every distinct pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block: ring, long-range, and star connectivity
                # 1. Nearest-neighbor ring (with periodic boundaries)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range connections: connect qubits separated by n_qubits//2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])

                # 3. Star connectivity: choose a hub as (layer mod n_qubits) and connect it to all other qubits
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
