import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerDependentScaledUniformMapWithExtraCP(BaseFeatureMap):
    """Layer-Dependent Scaled Uniform Map with Extra CP Entanglement feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (groups) of 10 features each.
    Each feature is robustly normalized via a fixed linear function f(x) = a*x + b, where the parameters a and b are
    typically computed from quantile statistics (e.g., the 5th and 95th quantiles) to confine the values within a
    controlled window. In every layer, a calibration-based scaling multiplier αₗ (close to unity) modulates the
    rotation angles of paired Rₓ and R_z gates. The rotation angle for each qubit in layer l is computed as:
        angle = π · αₗ · f(x) = π · αₗ · (a*x + b).
    After encoding the features through these rotations, a fixed ring entanglement (implemented via cyclic CNOT gates)
    is applied to couple adjacent qubits. Subsequently, an extra preset controlled-phase (CP) entanglement is applied
    between nonadjacent qubits (e.g., pairing qubit i with qubit i+N/2) to enhance global state mixing while
    reducing crosstalk. This design leverages non-trainable, linear transformations and fixed entanglement patterns to
    achieve robust, noise-resilient quantum feature mapping on NISQ devices.

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
      b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
      cp_phase (float): Phase angle for the extra CP entanglement (default: π/4).
      layer_scales (np.ndarray): A 1D array of layer-dependent scaling multipliers (αₗ) with length (80/n_qubits).
                                 If None, defaults to an array of ones.
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4,
                 layer_scales: np.ndarray = None) -> None:
        """Initialize the Layer-Dependent Scaled Uniform Map with Extra CP Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
            b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
            cp_phase (float): Phase angle for extra CP entanglement (default: π/4).
            layer_scales (np.ndarray): Array of layer-dependent scaling multipliers (αₗ) of length (80/n_qubits).
                                       If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For n_qubits=10, this is 8 layers
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        if layer_scales is None:
            self.layer_scales = np.ones(self.n_layers)
        else:
            layer_scales = np.array(layer_scales)
            if layer_scales.shape[0] != self.n_layers:
                raise ValueError(f"layer_scales must have length {self.n_layers}, but got {layer_scales.shape[0]}.")
            self.layer_scales = layer_scales
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply ring entanglement using cyclic CNOT gates over the qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cp_entanglement(self) -> None:
        """Apply extra controlled-phase (CP) entanglement via ControlledPhaseShift gates between nonadjacent qubits.

        For a circuit with an even number of qubits, this pairs qubit i with qubit i + n_qubits/2.
        """
        half = self.n_qubits // 2
        for i in range(half):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layer-Dependent Scaled Uniform Map with Extra CP Entanglement.

        The 80-dimensional input vector x is uniformly partitioned into self.n_layers layers. For each layer l and for each
        qubit q, the corresponding feature is normalized using f(x) = a*x + b and the rotation angle is computed as:
            angle = π · αₗ · f(x),
        where αₗ is the layer-dependent scaling multiplier for layer l. Paired R_z and R_x rotations encode the feature.
        After encoding, a ring entanglement pattern is applied followed by extra CP entanglement to enhance global mixing.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        for layer in range(self.n_layers):
            # Apply local rotations for each qubit in the layer
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                # Normalize the feature: f(x) = a * x + b
                normalized_value = self.a * x[feature_index] + self.b
                # Compute the rotation angle with layer-dependent scaling multiplier
                angle = self.feature_scale * self.layer_scales[layer] * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Apply ring entanglement
            self._apply_ring_entanglement()
            
            # Apply extra CP entanglement
            self._apply_cp_entanglement()
