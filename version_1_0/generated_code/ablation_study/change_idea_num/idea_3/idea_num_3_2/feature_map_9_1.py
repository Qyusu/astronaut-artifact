import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformAlternatingRotationMapWithFixedGlobalPhaseOffset(BaseFeatureMap):
    """Uniform Alternating Rotation Map with Fixed Global Phase Offset feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (each with 10 features).
    Each feature is normalized via a fixed linear function f(x) = a * x + b, where a and b are derived from the 10th
    and 90th percentiles of the training data. The normalized features are encoded using rotation gates with angles
    computed as π · f(x). In every layer, the rotation order is fixed: for odd-numbered layers (1, 3, 5, 7) the rotations
    are applied as Rₓ(π·f(x)) followed by R_z(π·f(x)), while for even-numbered layers (2, 4, 6, 8) the order is reversed
    (R_z(π·f(x)) then Rₓ(π·f(x))).

    After the single-qubit rotations in each layer, a local ring entanglement is applied using cyclic CNOT gates, followed
    by a cyclic permutation operator (implemented via sequential SWAPs for a cyclic left shift) to optimize connectivity.
    Finally, a fixed global phase offset U_offset = ⨂ R_z(φ) with φ = π/20 is applied uniformly across all qubits,
    and a global controlled-phase (CP) entanglement layer (implemented as a complete graph) is applied to consolidate
    inter-qubit correlations.

    The overall unitary transformation is given by:
        Φ(x) = U_CP^(global) · ( ⨂_(q=1)^(10) R_z(π/20) ) · ∏_(l=1)^(8) [ P_cyclic · U_ring^(l) · ( ⨂_(q=1)^(10)
                      { R_x(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q}))  if l is odd,
                        R_z(π·f(x_{(l-1)*10+q})) R_x(π·f(x_{(l-1)*10+q}))  if l is even } ) ] |0⟩,
    where f(x) = a*x + b.

    Hyperparameters:
      n_qubits       (int): Number of qubits (default: 10). Must evenly divide 80.
      a              (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b              (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      offset_phi     (float): Global phase offset φ for the U_offset operator (default: π/20).
      cp_phase_global(float): Phase angle for the global CP entanglement layer (default: π/4).
    """
    
    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, offset_phi: float = np.pi/20,
                 cp_phase_global: float = np.pi/4) -> None:
        """Initialize the Uniform Alternating Rotation Map with Fixed Global Phase Offset feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x)=a*x+b (default: 1.0).
            b (float): Intercept for f(x)=a*x+b (default: 0.0).
            offset_phi (float): Global phase offset φ for the U_offset operator (default: π/20).
            cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For example, 8 layers if n_qubits = 10
        self.a = a
        self.b = b
        self.offset_phi = offset_phi
        self.cp_phase_global = cp_phase_global
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply a local ring entanglement using cyclic CNOT gates on the qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) to reorder the qubits."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_phase_offset(self) -> None:
        """Apply the fixed global phase offset U_offset = ⨂ R_z(offset_phi) across all qubits."""
        for q in range(self.n_qubits):
            qml.RZ(phi=self.offset_phi, wires=q)

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase (CP) entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits,
        forming a complete graph entanglement.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_global, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Alternating Rotation Map with Fixed Global Phase Offset.
        
        The input vector x (of shape (80,)) is uniformly partitioned into 8 layers of 10 features each.
        For each layer l (0-indexed):
          - Each feature is normalized using f(x) = a*x + b, and the rotation angle is computed as
            angle = π * f(x).
          - In odd-numbered layers (when using 1-indexing, i.e. l+1 is odd), the rotations are applied as
            Rₓ(angle) followed by R_z(angle).
          - In even-numbered layers (l+1 is even), the rotations are applied as R_z(angle) followed by Rₓ(angle).
        After applying the single-qubit rotations for a layer, a local ring entanglement operator (cyclic CNOT gates)
        and a cyclic permutation operator (cyclic left-shift using SWAPs) are applied to mix the qubit states.
        Once all layers are processed, a fixed global phase offset is applied across all qubits and finally a global CP
        entanglement layer is applied to the entire register.
        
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
