import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformAlternatingRotationMapWithoutExtraPhaseOffsets(BaseFeatureMap):
    """Uniform Alternating Rotation Map without Extra Phase Offsets.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers of 10 features each.
    Each feature is normalized using a fixed linear function f(x) = a*x + b, where the parameters a and b are determined
    from the 10th and 90th percentiles of the training data. This normalization ensures that the rotation angles
    (computed as π·f(x)) remain within an optimal range.

    Within each layer, the rotations are applied in an alternating order:
      - For odd-numbered layers (1, 3, 5, 7), the rotations are applied as Rₓ(π·f(x)) followed by R_z(π·f(x)).
      - For even-numbered layers (2, 4, 6, 8), the order is reversed: R_z(π·f(x)) followed by Rₓ(π·f(x)).

    After the local rotations, a fixed ring entanglement operator is applied via cyclic CNOT gates to mix adjacent qubit
    states, followed by a hardware-optimized cyclic permutation operator that reorders the qubits in a cyclic left-shift
    manner. Finally, a single global controlled-phase (CP) entanglement layer is applied over the entire qubit register
    (via a complete graph) to enable robust global mixing.

    This design maintains a strictly non-trainable, linear encoding without any extra phase offsets, thereby avoiding
    calibration complexities.

    Hyperparameters:
      n_qubits   (int): Number of qubits (default: 10). Must evenly divide 80.
      a          (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b          (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      cp_phase   (float): Phase angle for the global CP entanglement (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Uniform Alternating Rotation Map without Extra Phase Offsets.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
            b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
            cp_phase (float): Phase angle for the global CP entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For example, 8 layers if n_qubits = 10
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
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

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase (CP) entanglement layer over the entire qubit register.

        This is implemented by applying a ControlledPhaseShift gate between every pair of distinct qubits,
        forming a complete graph entanglement structure.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Alternating Rotation Map without Extra Phase Offsets.

        The input vector x (of shape (80,)) is uniformly partitioned into 8 layers (each with 10 features).
        For each layer l (0-indexed):
          - Each feature is normalized using f(x) = a*x + b and scaled by π to obtain the rotation angle.
          - For odd-numbered layers (when using 1-indexing, i.e. l+1 is odd), the rotation order is: Rₓ then R_z.
          - For even-numbered layers (l+1 is even), the order is reversed: R_z then Rₓ.
        After the local rotations of each layer, a fixed ring entanglement operator is applied, followed by a cyclic
        permutation operator. Finally, a global CP entanglement layer is applied to the entire register.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        for l in range(self.n_layers):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Apply the fixed linear normalization: f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                # Compute the rotation angle as π * f(x)
                angle = self.feature_scale * normalized_value
                # Apply rotations in alternating order based on layer parity (1-indexed)
                if (l + 1) % 2 == 1:  # Odd-numbered layer: Rₓ then R_z
                    qml.RX(phi=angle, wires=q)
                    qml.RZ(phi=angle, wires=q)
                else:  # Even-numbered layer: R_z then Rₓ
                    qml.RZ(phi=angle, wires=q)
                    qml.RX(phi=angle, wires=q)
            # Apply local ring entanglement
            self._apply_ring_entanglement()
            # Apply cyclic permutation operator
            self._apply_cyclic_permutation()
        
        # Apply a single global CP entanglement layer over the entire qubit register
        self._apply_global_cp_entanglement()
