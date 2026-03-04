import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ConsistentRotationWith10th90thNormalizationAndDoubleGlobalCPEntanglement(BaseFeatureMap):
    """Consistent Rotation with 10th-90th Normalization and Double Global CP Entanglement feature map.

    This feature map processes an 80-dimensional PCA-reduced input by uniformly partitioning it into 8 layers (each containing 10 features).
    Each feature is normalized using a fixed linear function

        f(x) = a * x + b,

    where the parameters a and b are determined from the 10th and 90th percentiles of the training data.
    This robust normalization scales the features so that the corresponding rotation angles (π · f(x)) remain in an
    optimal range. In every layer, each qubit is rotated in a consistent order: first an Rₓ rotation with angle π·f(x),
    followed by an R_z rotation with the same angle. This yields homogeneous state preparation across layers.

    Local entanglement is induced by applying a fixed ring entanglement operator (via cyclic CNOT gates) followed by a
    cyclic permutation operator (implemented as sequential SWAPs to perform a cyclic left shift) to suit the device's
    connectivity. To capture inter-group correlations, the circuit is divided into two blocks:
      - Block 1 processes layers 1 to 4, and is followed by a mid-circuit global controlled-phase (CP) entanglement
        layer (U_CP^(mid)).
      - Block 2 processes layers 5 to 8, and is followed by a final global CP entanglement layer (U_CP^(global))
        that consolidates overall entanglement.

    The overall unitary operation is given by:

      Φ(x) = U_CP^(global) · [∏(l=5 to 8) (P_cyclic · U_ring^(l) · (⊗(q=1)^10 Rₓ(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q}))) )]
             · U_CP^(mid) · [∏(l=1 to 4) (P_cyclic · U_ring^(l) · (⊗(q=1)^10 Rₓ(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q}))) )] |0⟩,

    where f(x) = a * x + b.

    Hyperparameters:
      n_qubits          (int): Number of qubits (default: 10). Must evenly divide 80.
      a                 (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b                 (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      cp_phase_mid      (float): Phase angle for the mid global CP entanglement layer (default: π/4).
      cp_phase_global   (float): Phase angle for the final global CP entanglement layer (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0,
                 cp_phase_mid: float = np.pi/4, cp_phase_global: float = np.pi/4) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
            b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
            cp_phase_mid (float): Phase angle for the mid global CP entanglement layer (default: π/4).
            cp_phase_global (float): Phase angle for the final global CP entanglement layer (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # e.g., 8 layers when n_qubits=10
        self.a = a
        self.b = b
        self.cp_phase_mid = cp_phase_mid
        self.cp_phase_global = cp_phase_global
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply local ring entanglement using cyclic CNOT gates."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) to reorder qubits."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self, phase: float) -> None:
        """Apply a global controlled-phase (CP) entanglement layer over all qubits with the given phase."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=phase, wires=[i, j])

    def _block(self, x: np.ndarray, start_layer: int, end_layer: int) -> None:
        """Apply the block of layers from start_layer (inclusive) to end_layer (exclusive).

        For each layer, the rotations are applied in the fixed order: Rₓ then R_z on each qubit, with angles calculated as
        angle = π · (a*x + b). Local ring entanglement and cyclic permutation operators follow each layer.
        """
        for l in range(start_layer, end_layer):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Normalize feature using f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RX(phi=angle, wires=q)
                qml.RZ(phi=angle, wires=q)
            self._apply_ring_entanglement()
            self._apply_cyclic_permutation()

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The input vector x (of shape (80,)) is partitioned into 8 layers (each with 10 features).
        The circuit is constructed in two blocks:
          - Block 1: Layers 1 to 4 are applied (indices 0 to 3).
          - A mid global CP entanglement layer (with phase cp_phase_mid) is then applied.
          - Block 2: Layers 5 to 8 are applied (indices 4 to 7).
          - Finally, a global CP entanglement layer (with phase cp_phase_global) is applied.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Block 1: Process layers 0 to 3 (i.e., layers 1-4)
        self._block(x, 0, 4)
        # Apply mid global CP entanglement layer
        self._apply_global_cp_entanglement(self.cp_phase_mid)
        
        # Block 2: Process layers 4 to 8 (i.e., layers 5-8)
        self._block(x, 4, self.n_layers)
        # Apply final global CP entanglement layer
        self._apply_global_cp_entanglement(self.cp_phase_global)
