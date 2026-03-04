import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedQuantileCalibrationSingleGlobalCPMap(BaseFeatureMap):
    """Optimized Quantile Calibration Single Global CP Map feature map.

    This feature map begins by reducing the input to an 80-dimensional PCA-reduced vector and then uniformly
    partitions it into 8 layers (each containing 10 features) to ensure balanced encoding. Each feature is robustly
    normalized using a fixed linear function: f(x) = a*x + b, where the parameters a and b are determined from the
    12th and 88th quantiles of the training data, thus confining the resulting rotation angles (π·f(x)) within
    an optimal range. The normalized features are encoded via paired R_z and R_x rotations with angles set to
    π·f(x), ensuring a strictly non-trainable, linear embedding of classical data into the quantum state.

    Within each layer, a local ring entanglement operation (implemented using cyclic CNOT gates) enhances intra-group
    correlations. After processing all layers, a hardware-aware cyclic permutation operator is applied to reorder the
    qubits in a cyclic left-shift fashion, which optimally exploits the device’s native connectivity. Finally, a single
    global controlled-phase (CP) entanglement layer is applied over the entire qubit register in a complete-graph
    style to capture robust inter-qubit correlations.

    The overall unitary operation is given by:
        Φ(x) = U_CP^(global) · P_cyclic · [ ⨂_(l=1)^8 ( U_ring^(l) · ( ⨂_(q=1)^10 R_z(π·f(x_{(l-1)*10+q})) R_x(π·f(x_{(l-1)*10+q})) ) ) ] |0⟩,
    where f(x) = a*x + b.

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      cp_phase (float): Phase angle for the global CP entanglement layer (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Optimized Quantile Calibration Single Global CP Map feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x)=a*x+b (default: 1.0).
            b (float): Intercept for f(x)=a*x+b (default: 0.0).
            cp_phase (float): Phase angle for the global CP entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For example, 8 layers if n_qubits=10
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply a fixed ring entanglement using cyclic CNOT gates on the current qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator that reorders the qubits in a cyclic left-shift fashion.

        This operator is designed to be hardware-aware, minimizing the need for extra SWAP operations.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global CP entanglement layer over the entire qubit register.

        This operator applies a ControlledPhaseShift gate between every pair of distinct qubits, forming a
        complete graph of entanglement.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Quantile Calibration Single Global CP Map.
        
        The input vector x (of shape (80,)) is uniformly partitioned into 8 layers (each with 10 features).
        In each layer, every feature is normalized using f(x)=a*x+b and encoded via paired R_z and R_x rotations
        with angles computed as π·f(x). A local ring entanglement operation is applied to each layer to
        enhance intra-group correlations. After processing all layers, a cyclic permutation operator reorders the qubits
        to match the hardware connectivity constraints, followed by a single global CP entanglement layer that
        reinforces inter-qubit correlations across the entire register.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each of the 8 layers sequentially
        for layer in range(self.n_layers):
            # For each qubit in the current layer, apply rotations based on the normalized feature
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Apply local ring entanglement for this layer
            self._apply_ring_entanglement()
        
        # Reorder qubits using the cyclic permutation operator
        self._apply_cyclic_permutation()
        
        # Apply a single global CP entanglement layer over the entire qubit register
        self._apply_global_cp_entanglement()
