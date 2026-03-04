import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RobustQuantileNormalizedRotationMapWithAdditionalCP(BaseFeatureMap):
    """Robust Quantile-Normalized Rotation Map with Additional CP Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by uniformly dividing it into 8 layers of 10 features each.
    Each feature is robustly normalized via a fixed linear function f(x) = a*x + b. Typically, the parameters a and b
    should be computed from the 5th and 95th quantiles of the PCA data to confine the normalized values within a tight
    range and mitigate over-rotation. Optionally, a non-trainable pre-filter based on the median absolute deviation
    can be applied to suppress noise prior to encoding.

    After normalization, each feature is encoded onto a corresponding qubit using paired rotations: an R_z gate
    followed by an R_x gate, with rotation angles set to π·f(x). Within each layer, a two-stage entanglement
    sequence is applied. First, a fixed ring entanglement pattern (via cyclic CNOT gates) couples adjacent qubits.
    Optionally, a fixed permutation operator (e.g., a reversal using SWAP gates) can be applied to reorder the qubits.
    Finally, an additional lightweight CP entanglement is implemented using controlled phase-shift gates applied
    between selected nonadjacent qubits (e.g. pairing qubits i and i+n_qubits/2).

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a (float): Slope for the robust linear normalization function f(x) = a*x + b (default: 1.0).
      b (float): Intercept for the robust linear normalization function f(x) = a*x + b (default: 0.0).
      cp_phase (float): Phase angle for the controlled phase entanglement (default: π/4).
      apply_prefilter (bool): Whether to apply a robust pre-filter based on the median absolute deviation (default: False).
      apply_permutation (bool): Whether to apply a fixed permutation operator to reorder qubits (default: False).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4,
                 apply_prefilter: bool = False, apply_permutation: bool = False) -> None:
        """Initialize the Robust Quantile-Normalized Rotation Map with Additional CP Entanglement.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x) = a*x + b (default: 1.0).
            b (float): Intercept for f(x) = a*x + b (default: 0.0).
            cp_phase (float): Phase angle to be used in controlled phase entanglement (default: π/4).
            apply_prefilter (bool): Whether to apply a robust pre-filter using median absolute deviation (default: False).
            apply_permutation (bool): Whether to apply a fixed permutation operator after ring entanglement (default: False).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # Expected to be 8 layers for default settings
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.apply_prefilter = apply_prefilter
        self.apply_permutation = apply_permutation
        self.feature_scale = np.pi  # Scaling factor for rotations

    def _prefilter(self, x: np.ndarray) -> np.ndarray:
        """Apply a robust pre-filter to suppress noise using the median absolute deviation.

        Args:
            x (np.ndarray): Input feature vector.

        Returns:
            np.ndarray: The pre-filtered feature vector.
        """
        median_val = np.median(x)
        mad = np.median(np.abs(x - median_val))
        if mad < 1e-8:
            mad = 1.0  # Prevent division by zero
        return (x - median_val) / mad

    def _apply_permutation_operator(self) -> None:
        """Apply a fixed permutation operator to reorder qubits in a predictable manner.

        This implementation uses a simple reversal permutation by swapping qubit i with qubit (n_qubits - i - 1).
        """
        for i in range(self.n_qubits // 2):
            target = self.n_qubits - i - 1
            qml.SWAP(wires=[i, target])

    def _apply_ring_entanglement(self) -> None:
        """Apply a standard ring entanglement using cyclic CNOT gates.
        """
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cp_entanglement(self) -> None:
        """Apply additional lightweight CP entanglement across selected nonadjacent qubits.

        For a 10-qubit device, this pairs qubits 0 with 5, 1 with 6, etc., using ControlledPhaseShift gates.
        """
        half = self.n_qubits // 2
        for i in range(half):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Robust Quantile-Normalized Rotation Map with Additional CP Entanglement.

        The 80-dimensional input vector is first (optionally) pre-filtered to suppress noise. Then, it is uniformly
        partitioned into layers. In each layer, each feature is normalized via f(x) = a*x + b, and the rotation angle
        is computed as π * f(x). Paired R_z and R_x rotations encode the feature.

        After the local rotations for each layer, a two-stage entanglement is applied:
          1. A ring entanglement using cyclic CNOT gates.
          2. Optionally, a fixed permutation operator is applied to reorder the qubits.
          3. Additional CP entanglement is applied via ControlledPhaseShift gates between selected nonadjacent qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Optionally apply the pre-filter to suppress noise
        if self.apply_prefilter:
            x = self._prefilter(x)

        # Process each layer
        for layer in range(self.n_layers):
            # Apply paired rotations for each qubit in the layer
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                # Robust linear normalization: f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # First stage entanglement: Ring entanglement
            self._apply_ring_entanglement()
            
            # Optionally apply a fixed permutation operator
            if self.apply_permutation:
                self._apply_permutation_operator()
            
            # Second stage entanglement: Additional CP entanglement
            self._apply_cp_entanglement()
