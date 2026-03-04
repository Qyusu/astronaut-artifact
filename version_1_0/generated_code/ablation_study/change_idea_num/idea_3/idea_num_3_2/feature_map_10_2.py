import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ConsistentRotationWith10th90thNormalizationAndDoubleGlobalCPEntanglement(BaseFeatureMap):
    """Consistent Rotation with 10th-90th Normalization and Double Global CP Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by uniformly partitioning it into 8 layers
    (groups) of 10 features each. Each feature is normalized using a fixed linear function,
        f(x) = a * x + b,
    where the parameters a and b are computed from the 10th and 90th percentiles of the training data.
    This robust normalization ensures that the rotation angles, computed as π · f(x), are kept within an
    optimal range for the quantum device.

    In every layer, the encoded data is applied consistently using the rotation sequence: 
    Rₓ(π · f(x)) followed by R_z(π · f(x)) on each qubit. Local mixing is then induced by applying a
    fixed ring entanglement operator (via cyclic CNOT gates) and a cyclic permutation operator (implemented
    via sequential SWAP gates for a cyclic left-shift) to adapt to the hardware connectivity.

    To further capture inter-group correlations, two distinct global controlled-phase (CP) entanglement
    layers are introduced: a mid-circuit global CP entanglement (U_CP^(mid)) is applied after processing the
    first 4 layers, and a final global CP entanglement (U_CP^(global)) follows after processing all 8 layers.

    The overall unitary transformation is given by:

        Φ(x) = U_CP^(global) · [ ∏_{l=5}^{8} (P_cyclic · U_ring^(l) · ( ⨂_{q=1}^{10} Rₓ(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q})) )) ]
               · U_CP^(mid) · [ ∏_{l=1}^{4} (P_cyclic · U_ring^(l) · ( ⨂_{q=1}^{10} Rₓ(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q})) )) ] |0⟩,

    where f(x)= a*x+b.

    Hyperparameters:
      n_qubits         (int): Number of qubits (default: 10). Must evenly divide 80.
      a                (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b                (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      cp_phase_mid     (float): Phase angle for the mid global CP entanglement layer (default: π/4).
      cp_phase_global  (float): Phase angle for the final global CP entanglement layer (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0,
                 cp_phase_mid: float = np.pi/4, cp_phase_global: float = np.pi/4) -> None:
        """Initialize the Consistent Rotation with 10th-90th Normalization and Double Global CP Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x)=a*x+b (default: 1.0).
            b (float): Intercept for f(x)=a*x+b (default: 0.0).
            cp_phase_mid (float): Phase angle for the mid global CP entanglement (default: π/4).
            cp_phase_global (float): Phase angle for the final global CP entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For example, 8 layers for a 10-qubit simulator
        self.a = a
        self.b = b
        self.cp_phase_mid = cp_phase_mid
        self.cp_phase_global = cp_phase_global
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply local ring entanglement using cyclic CNOT gates on the current qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) to reorder the qubits."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_mid_global_cp_entanglement(self) -> None:
        """Apply the mid global CP entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits using cp_phase_mid.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_mid, wires=[i, j])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply the final global CP entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits using cp_phase_global.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_global, wires=[i, j])

    def _block(self, x: np.ndarray, start_layer: int, end_layer: int) -> None:
        """Process a block of layers from start_layer (inclusive) to end_layer (exclusive).

        For each layer, apply the fixed sequence of rotations: Rₓ(π·f(x)) followed by R_z(π·f(x)) on each qubit,
        then apply local ring entanglement and a cyclic permutation.
        """
        for l in range(start_layer, end_layer):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Normalize the feature using f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                # Apply rotations in fixed order: Rₓ then R_z
                qml.RX(phi=angle, wires=q)
                qml.RZ(phi=angle, wires=q)
            self._apply_ring_entanglement()
            self._apply_cyclic_permutation()

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Consistent Rotation with 10th-90th Normalization and Double Global CP Entanglement feature map.
        
        The input vector x (of shape (80,)) is divided into 8 layers (each with 10 features).
        The circuit is constructed in two blocks:
          - The first block processes layers 1 to 4 (indices 0 to 3) using the fixed rotation sequence (Rₓ then R_z),
            followed by a mid global CP entanglement layer.
          - The second block processes layers 5 to 8 (indices 4 to 7) in the same manner, followed by a final
            global CP entanglement layer.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process first block: layers 0-3 (corresponding to layers 1 to 4)
        self._block(x, 0, 4)
        # Apply mid global CP entanglement layer
        self._apply_mid_global_cp_entanglement()
        
        # Process second block: layers 4-8 (corresponding to layers 5 to 8)
        self._block(x, 4, self.n_layers)
        # Apply final global CP entanglement layer
        self._apply_global_cp_entanglement()
