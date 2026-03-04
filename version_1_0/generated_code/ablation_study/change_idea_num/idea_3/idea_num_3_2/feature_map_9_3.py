import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridConsistentWithMinimalGlobalPhaseOffset(BaseFeatureMap):
    """Hybrid Consistent with Minimal Global Phase Offset feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers of 10 features each.
    Each feature is normalized using a fixed linear function f(x) = a*x + b, where the parameters a and b are computed
    from the 10th and 90th percentiles of the training data. The normalized features are encoded using a fixed sequence
    of rotations: an Rₓ gate followed by an R_z gate, with rotation angles given by π · f(x). This fixed, non-trainable
    encoding minimizes calibration variability and produces a consistent qubit state.

    After the single-qubit rotations in each layer, a local ring entanglement operator (implemented via cyclic CNOT gates)
    is applied to mix adjacent qubit states. This is further refined by a cyclic permutation operator that reorders the
    qubits in a cyclic left-shift manner, tailored to the hardware connectivity. Following the layer-wise processing,
    a minimal global phase offset is introduced by applying an R_z rotation with φ = π/30 uniformly across all qubits.
    Finally, a global controlled-phase (CP) entanglement layer (implemented as a complete-graph entangling operator)
    consolidates inter-qubit correlations, yielding a robust quantum feature map that is both noise-resilient and
    computationally efficient.

    The overall unitary transformation is given by:

      Φ(x) = U_CP^(global) · ( ⨂_(q=1)^(10) R_z(π/30) ) · ∏_(l=1)^(8) [ P_cyclic · U_ring^(l) · ( ⨂_(q=1)^(10) [ R_x(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q})) ] ) ] |0⟩,

    where f(x) = a*x + b.

    Hyperparameters:
      n_qubits       (int): Number of qubits (default: 10). Must evenly divide 80.
      a              (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b              (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      offset_phi     (float): Global phase offset φ for the R_z gate applied to all qubits (default: π/30).
      cp_phase_global(float): Phase angle for the global CP entanglement layer (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, offset_phi: float = np.pi/30,
                 cp_phase_global: float = np.pi/4) -> None:
        """Initialize the Hybrid Consistent with Minimal Global Phase Offset feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x)=a*x+b (default: 1.0).
            b (float): Intercept for f(x)=a*x+b (default: 0.0).
            offset_phi (float): Global phase offset φ for the R_z gate (default: π/30).
            cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For a 10-qubit simulator, this yields 8 layers
        self.a = a
        self.b = b
        self.offset_phi = offset_phi
        self.cp_phase_global = cp_phase_global
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply a local ring entanglement using cyclic CNOT gates over the qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) to reorder the qubits."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_global, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Consistent with Minimal Global Phase Offset feature map.
        
        The input vector x (of shape (80,)) is uniformly partitioned into 8 layers (each with 10 features).
        In each layer, for each qubit, the feature is normalized using f(x) = a*x + b and the rotation angle is
        computed as angle = π · f(x). The rotations are then applied in a fixed sequence: Rₓ followed by R_z.
        After the single-qubit rotations for a layer, a local ring entanglement operator (cyclic CNOT gates) is
        applied, followed by a cyclic permutation operator (cyclic left-shift via SWAPs) to organize the qubits
        according to the hardware's connectivity.
        After processing all layers, a fixed global phase offset is applied by performing an R_z rotation with
        angle φ = offset_phi on each qubit, and finally, a global CP entanglement layer is applied to consolidate
        inter-qubit correlations.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each layer sequentially
        for l in range(self.n_layers):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                # Fixed rotation sequence: Rₓ then R_z
                qml.RX(phi=angle, wires=q)
                qml.RZ(phi=angle, wires=q)
            # Apply local entanglement and permutation for the layer
            self._apply_ring_entanglement()
            self._apply_cyclic_permutation()
        
        # Apply the fixed global phase offset across all qubits
        for q in range(self.n_qubits):
            qml.RZ(phi=self.offset_phi, wires=q)
        
        # Apply the global controlled-phase entanglement layer over the entire register
        self._apply_global_cp_entanglement()
