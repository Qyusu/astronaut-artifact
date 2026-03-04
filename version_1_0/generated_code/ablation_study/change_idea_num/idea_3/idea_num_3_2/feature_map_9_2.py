import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ConsistentRotationWith5th95thNormalization(BaseFeatureMap):
    """Consistent Rotation with 5th-95th Normalization feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers of 10 features each.
    Each feature is normalized using a fixed linear function f(x) = a*x + b, where the parameters a and b are
    computed from the 5th and 95th percentiles of the training data. This robust normalization mitigates outliers
    while expanding the effective rotation angle range. The normalized features are encoded using a consistent
    sequence of rotations: first an Rₓ gate followed by an R_z gate, with angles given by π·f(x).

    After the single-qubit rotations in each layer, a local ring entanglement operator is applied using cyclic
    CNOT gates to mix adjacent qubit states, which is further refined by a cyclic permutation operator designed
    to leverage the hardware's native connectivity. Finally, a single global controlled-phase (CP) entanglement
    layer (implemented as a complete graph over the qubits) consolidates correlations across all qubits.

    Overall, the unitary transformation is given by:

      Φ(x) = U_CP^(global) · ∏(l=1)^8 [ P_cyclic · U_ring^(l) · ( ⨂(q=1)^10 Rₓ(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q})) ) ] |0⟩,

    where f(x)=a*x+b.

    Hyperparameters:
      n_qubits  (int): Number of qubits (default: 10). Must evenly divide 80.
      a         (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b         (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      cp_phase  (float): Phase angle for the global CP entanglement layer (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Consistent Rotation with 5th-95th Normalization feature map.

        Args:
            n_qubits (int): Number of qubits, must evenly divide 80 (default: 10).
            a (float): Slope for f(x)=a*x+b (default: 1.0).
            b (float): Intercept for f(x)=a*x+b (default: 0.0).
            cp_phase (float): Phase angle for the global CP entanglement layer (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # Expected to be 8 layers for a 10-qubit simulator
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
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
        """Apply a global controlled-phase (CP) entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Consistent Rotation with 5th-95th Normalization feature map.
        
        The 80-dimensional input vector x is uniformly partitioned into 8 layers (each with 10 features).
        For each layer l (0-indexed), each feature is normalized using f(x) = a*x + b and its rotation angle is computed
        as angle = π · f(x). The rotations are consistently applied in the order: Rₓ then R_z.
        After processing the single-qubit rotations in each layer, a local ring entanglement operator is applied
        via cyclic CNOT gates, followed by a cyclic permutation operator (implemented via SWAP gates to perform a
        cyclic left-shift). Finally, a global CP entanglement layer is applied over the entire qubit register.
        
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
                # Consistent rotation order: Rₓ followed by R_z
                qml.RX(phi=angle, wires=q)
                qml.RZ(phi=angle, wires=q)
            # Apply local ring entanglement in the current layer
            self._apply_ring_entanglement()
            # Apply cyclic permutation to reorder qubits
            self._apply_cyclic_permutation()
        
        # Apply a single global CP entanglement layer over the entire qubit register
        self._apply_global_cp_entanglement()
