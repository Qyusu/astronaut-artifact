import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports if needed


class UniformSoftClippedGlobalEmphasisFeatureMap(BaseFeatureMap):
    """
    Uniform Soft-Clipped Global Emphasis Feature Map

    This feature map maps an 80-dimensional input feature vector onto a 10-qubit quantum system using an
    overlapping sliding window defined by s(l, j) = (3*l + j) mod 80. This guarantees consistent re-uploading 
    of each feature with a fixed qubit ordering. The rotation encoding is strictly linear and non-trainable:
      - Even layers employ an RX-RY sequence: first an RX rotation followed by an RY rotation.
      - Odd layers employ an RX-RZ sequence: first an RX rotation followed by an RZ rotation.
    The rotation angles for each qubit are computed as the product of the corresponding input feature, its 
    associated unnormalized PCA variance factor, and a scaling constant. The result is then passed through a 
    soft clipping function F(θ) = max(-θ_max, min(θ, θ_max)) to moderate extreme values.

    Entanglement is scheduled uniformly:
      - Layers with l mod 4 == 0 apply full all-to-all connectivity using CNOT gates between every pair of qubits,
        ensuring robust global mixing.
      - All other layers use a simple nearest-neighbor ring connectivity (with periodic boundary conditions) 
        to capture local correlations.

    The scaling constants (s_alpha, s_beta, s_gamma) and the clipping threshold (θ_max) can be pre-calibrated 
    based on the statistical properties of the PCA-reduced features and the noise characteristics of the target device.
    
    Args:
        BaseFeatureMap: Base class for feature maps.
    """

    def __init__(
        self,
        n_qubits: int,
        s_alpha: float = 1.0,  # Scaling constant for RX rotations
        s_beta: float = 1.0,   # Scaling constant for RY rotations in even layers
        s_gamma: float = 1.0,  # Scaling constant for RZ rotations in odd layers
        num_layers: int = 10,
        theta_max: float = np.pi,
        variance_factors: np.ndarray = None
    ) -> None:
        """Initialize the Uniform Soft-Clipped Global Emphasis Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input mapping).
            s_alpha (float, optional): Scaling constant for the RX rotation. Defaults to 1.0.
            s_beta (float, optional): Scaling constant for the RY rotation in even layers. Defaults to 1.0.
            s_gamma (float, optional): Scaling constant for the RZ rotation in odd layers. Defaults to 1.0.
            num_layers (int, optional): Number of layers in the circuit. Defaults to 10.
            theta_max (float, optional): Maximum allowed rotation angle (clipping threshold). Defaults to π.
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
        """Apply the soft clipping function F(θ) = max(-θ_max, min(θ, θ_max))."""
        return float(np.clip(angle, -self.theta_max, self.theta_max))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Soft-Clipped Global Emphasis Feature Map.

        For each layer l (0 <= l < num_layers) and each qubit j (0 <= j < n_qubits):
          - Compute the feature index as: feature_idx = (3*l + j) mod 80.
          - For even layers (l even):
                * Compute the RX rotation angle as F(s_alpha * v * x) and apply qml.RX.
                * Compute the RY rotation angle as F(s_beta * v * x) and apply qml.RY.
          - For odd layers (l odd):
                * Compute the RX rotation angle as F(s_alpha * v * x) and apply qml.RX.
                * Compute the RZ rotation angle as F(s_gamma * v * x) and apply qml.RZ.

        After data encoding, an entanglement block is applied:
          - If l mod 4 == 0: Full all-to-all connectivity using CNOT gates between every pair of qubits.
          - Otherwise: A nearest-neighbor ring connectivity is used (connections between adjacent qubits with periodic
            boundary conditions).

        Args:
            x (np.ndarray): An 80-dimensional input feature vector (PCA-reduced features).
        """
        for layer in range(self.num_layers):
            # Data encoding with overlapping sliding window: s(l, j) = (3*l + j) mod 80
            for j in range(self.n_qubits):
                feature_idx: int = (3 * layer + j) % self.input_dim
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Compute RX rotation angle (applied in all layers) with soft clipping
                angle_rx: float = self._soft_clip(self.s_alpha * variance * feature_value)

                if layer % 2 == 0:
                    # Even layer: RX then RY sequence
                    angle_ry: float = self._soft_clip(self.s_beta * variance * feature_value)
                    qml.RX(phi=angle_rx, wires=[j])
                    qml.RY(phi=angle_ry, wires=[j])
                else:
                    # Odd layer: RX then RZ sequence
                    angle_rz: float = self._soft_clip(self.s_gamma * variance * feature_value)
                    qml.RX(phi=angle_rx, wires=[j])
                    qml.RZ(phi=angle_rz, wires=[j])
            
            # Entanglement block
            if layer % 4 == 0:
                # Full all-to-all connectivity: apply CNOT between every pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Nearest-neighbor ring connectivity with periodic boundaries
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])
