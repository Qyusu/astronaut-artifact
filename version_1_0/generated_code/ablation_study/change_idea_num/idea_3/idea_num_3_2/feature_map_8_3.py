import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformAlternatingRotationMapWithFixedGlobalPhaseOffset(BaseFeatureMap):
    """Uniform Alternating Rotation Map with Fixed Global Phase Offset feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers of 10 features each.
    Each feature is normalized using a fixed linear function f(x) = a*x + b, where the parameters a and b are computed
    from the 10th and 90th percentiles of the training data, ensuring that the rotation angles (π·f(x)) remain within an
    optimal range. In every layer, the rotations are applied in an alternating fixed order: for odd-numbered layers (1, 3, 5, 7),
    the rotations are applied as Rₓ(π·f(x)) followed by R_z(π·f(x)); for even-numbered layers (2, 4, 6, 8), the order is reversed:
    R_z(π·f(x)) followed by Rₓ(π·f(x)).

    After the single-qubit rotations in each layer, a local ring entanglement operator (implemented via cyclic CNOT gates) is
    applied to mix adjacent qubit states, followed by a cyclic permutation operator (implemented as sequential SWAPs for a
    cyclic left-shift) to reorganize the qubits according to hardware connectivity. Finally, a fixed global phase
    offset U_offset = ⨂ R_z(φ) is applied uniformly across all qubits, and then a global controlled-phase (CP) entanglement
    layer (implemented as a complete graph over the qubits) further correlates the entire register.

    The overall unitary transformation is given by:
        Φ(x) = U_CP^(global) · U_offset · ∏ₗ₌₁⁸ [ P_cyclic · U_ring^(l) · ( ⨂₍q=1₎^(10) { 
                  Rₓ(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q})) 
              } ) ] |0⟩,
    where f(x) = a*x + b and U_offset = ⨂_{q=1}^{10} R_z(φ).

    Hyperparameters:
      n_qubits      (int): Number of qubits (default: 10). Must evenly divide 80.
      a             (float): Slope for f(x)=a*x+b (default: 1.0).
      b             (float): Intercept for f(x)=a*x+b (default: 0.0).
      offset_phi    (float): Global phase offset φ for the R_z gate in U_offset (default: π/8).
      cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0,
                 offset_phi: float = np.pi/8, cp_phase_global: float = np.pi/4) -> None:
        """Initialize the Uniform Alternating Rotation Map with Fixed Global Phase Offset feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
            b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
            offset_phi (float): Global phase offset φ for the R_z gate in U_offset (default: π/8).
            cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For a 10-qubit simulator, expect 8 layers
        self.a = a
        self.b = b
        self.offset_phi = offset_phi
        self.cp_phase_global = cp_phase_global
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply local ring entanglement using cyclic CNOT gates on the qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) to reorder the qubits."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_phase_offset(self) -> None:
        """Apply the fixed global phase offset U_offset = ⨂ R_z(φ) across all qubits."""
        for q in range(self.n_qubits):
            qml.RZ(phi=self.offset_phi, wires=q)

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase (CP) entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_global, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Alternating Rotation Map with Fixed Global Phase Offset.
        
        The input vector x (of shape (80,)) is uniformly partitioned into 8 layers of 10 features each.
        For each layer l (0-indexed):
          - Each feature is normalized using f(x) = a*x + b, and its rotation angle is computed as π · f(x).
          - In odd-numbered layers (l+1 odd), the rotations are applied in the order: Rₓ then R_z.
          - In even-numbered layers (l+1 even), the rotations are applied in the order: R_z then Rₓ.
        After processing the single-qubit rotations for each layer, a local ring entanglement (cyclic CNOT gates)
        is applied, followed by a cyclic permutation operator (cyclic left-shift).
        Once all layers have been processed, a global phase offset U_offset = ⨂ R_z(φ) is applied, and finally a
        global CP entanglement layer is applied across the entire qubit register.
        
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
                if (l + 1) % 2 == 1:  # Odd-numbered layer: Rₓ then R_z
                    qml.RX(phi=angle, wires=q)
                    qml.RZ(phi=angle, wires=q)
                else:  # Even-numbered layer: R_z then Rₓ
                    qml.RZ(phi=angle, wires=q)
                    qml.RX(phi=angle, wires=q)
            self._apply_ring_entanglement()
            self._apply_cyclic_permutation()
        
        self._apply_global_phase_offset()
        self._apply_global_cp_entanglement()
