import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedUniformMapWithStandardizedCyclicPermutation(BaseFeatureMap):
    """Streamlined Uniform Map with Standardized Cyclic Permutation feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (each with 10 features).
    Each feature is robustly normalized using the fixed linear function f(x) = a*x + b, where a and b are derived from
    the 10th and 90th percentiles of the training data. The normalized features are then encoded via paired R_z and R_x
    rotations with angles computed as π·f(x), ensuring a strictly non-trainable, linear encoding scheme.

    In each layer, after encoding, a local ring entanglement operation is applied using cyclic CNOT gates to mix adjacent
    qubit states. Once all layers are processed, a fixed cyclic permutation operator is employed that reorders the qubits
    in a cyclic left-shift manner to match the hardware connectivity. Finally, a single global controlled-phase (CP)
    entanglement layer is applied across the entire qubit register to reinforce global inter-qubit correlations while
    maintaining minimal circuit depth.

    Overall, the unitary mapping is given by:
        Φ(x) = U_CP^(global) · P_cyclic · [ ⨂_(l=1)^(8) ( U_ring^(l) · ( ⨂_(q=1)^(10) [ R_z(π·f(x_{(l-1)*10+q})) R_x(π·f(x_{(l-1)*10+q})) ] ) ) ] |0⟩,
    where f(x) = a*x + b.

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      cp_phase (float): Phase angle for the global CP entanglement (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Streamlined Uniform Map with Standardized Cyclic Permutation feature map.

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
        self.n_layers = 80 // self.n_qubits
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply local ring entanglement using cyclic CNOT gates on the current qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator that reorders the qubits in a cyclic left-shift manner."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase (CP) entanglement layer over the entire qubit register."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Uniform Map with Standardized Cyclic Permutation.
        
        The 80-dimensional input vector is uniformly partitioned into 8 layers (each with 10 features).
        For each layer, every feature is normalized using f(x)=a*x+b and encoded via paired R_z and R_x rotations
        with angles computed as π*f(x). A local ring entanglement is applied to promote intra-group mixing.
        After all layers are processed, a cyclic permutation operator reorders the qubits, and finally a single global
        CP entanglement layer is applied to enhance global correlations.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            self._apply_ring_entanglement()
        
        self._apply_cyclic_permutation()
        self._apply_global_cp_entanglement()
