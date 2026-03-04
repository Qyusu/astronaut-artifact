import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedUniformMapWithConsistentRotationOrder(BaseFeatureMap):
    """Simplified Uniform Map with Consistent Rotation Order feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers of 10 features each.
    Each feature is normalized using a fixed linear function f(x) = a * x + b, where a and b are derived from the
    10th and 90th percentiles of the training data. The normalized features are encoded via paired Rₓ and R_z
    rotations with angles computed as π · f(x). In every layer, the rotations are applied in the fixed order:
    Rₓ followed by R_z, ensuring consistent calibration across the circuit.

    After the single-qubit rotations in each layer, a local ring entanglement operator is applied using cyclic CNOT
    gates to mix adjacent qubit states. Then, a cyclic permutation operator (implemented via sequential SWAP gates
    to perform a cyclic left-shift) reorders the qubits to optimize local mixing according to the hardware's
    connectivity. Finally, a single global controlled-phase (CP) entanglement layer (implemented as a complete graph
    over the qubits) is applied to induce robust global correlations.

    The overall unitary transformation is given by:
      Φ(x) = U_CP^(global) · ∏ₗ₌₁^8 [ P_cyclic · U_ring^(l) · ( ⨂₍q=1₎^(10) ( Rₓ(π·f(x₍ₗ₋₁₎*10+q)) R_z(π·f(x₍ₗ₋₁₎*10+q)) ) ) ] |0⟩,
    where f(x) = a * x + b.

    Hyperparameters:
      n_qubits   (int): Number of qubits (default: 10), must evenly divide 80.
      a          (float): Slope for the normalization function f(x) = a * x + b (default: 1.0).
      b          (float): Intercept for the normalization function f(x) = a * x + b (default: 0.0).
      cp_phase   (float): Phase angle for the global CP entanglement (default: π/4).
    """
    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Simplified Uniform Map with Consistent Rotation Order feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x) = a * x + b (default: 1.0).
            b (float): Intercept for f(x) = a * x + b (default: 0.0).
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
        """Apply local ring entanglement using cyclic CNOT gates over the qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) to reorder the qubits."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase (CP) entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Uniform Map with Consistent Rotation Order feature map.
        
        The input feature vector x (of shape (80,)) is uniformly partitioned into 8 layers of 10 features each.
        For each layer, every feature is normalized using f(x) = a * x + b, and the rotation angle is computed as
        π · f(x). The rotations are then applied on each qubit in the fixed order: Rₓ followed by R_z.
        After the single-qubit rotations in each layer, a local ring entanglement operator is applied using cyclic
        CNOT gates, followed by a cyclic permutation operator that reorders the qubits via a cyclic left-shift.
        Finally, a single global CP entanglement layer is applied over the entire qubit register.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        for l in range(self.n_layers):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RX(phi=angle, wires=q)
                qml.RZ(phi=angle, wires=q)
            self._apply_ring_entanglement()
            self._apply_cyclic_permutation()
        
        self._apply_global_cp_entanglement()
