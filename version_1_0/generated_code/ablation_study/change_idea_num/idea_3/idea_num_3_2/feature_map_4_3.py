import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformQuantileNormalizedDoubleEntanglementMapWithFixedPermutation(BaseFeatureMap):
    """Uniform Quantile-Normalized Double Entanglement Map with Fixed Permutation feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (each with 10 features).
    Each feature is robustly normalized via a fixed linear function f(x) = a*x + b, with a and b chosen according
    to quantile statistics of the training data. The normalized feature values are then used to set rotation angles
    (computed as π · f(x)) for paired R_z and R_x rotations on the qubits. 

    After the local rotations, the circuit applies a layered entanglement structure:
      1. A fixed ring entanglement is implemented via cyclic CNOT gates to promote local mixing.
      2. A predetermined fixed permutation operator (here implemented via a reversal using SWAP gates) reorders the qubits,
         potentially aligning with the hardware's native connectivity.
      3. Finally, a controlled-phase (CP) entanglement is applied between nonadjacent qubits to enhance global state mixing.

    The overall unitary mapping is given by:
      Φ(x) = ∏ₗ₌₁⁸ [ U_CP^(l) · P · U_ring^(l) · ( ⊗₍q=1₎^(10) R_z(π·f(x₍ₗ₋₁₎*10+q)) R_x(π·f(x₍ₗ₋₁₎*10+q)) ) ] |0⟩,
    with f(x) = a*x + b.

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
      b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
      cp_phase (float): Phase angle for the controlled-phase entanglement (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Uniform Quantile-Normalized Double Entanglement Map with Fixed Permutation feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
            b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
            cp_phase (float): Phase angle for the controlled-phase entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For a 10-qubit simulator, expect 8 layers
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply a fixed ring entanglement using cyclic CNOT gates over all qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_fixed_permutation(self) -> None:
        """Apply a fixed permutation operator to reorder the qubits.

        This implementation uses a simple reversal permutation by swapping qubit i with qubit (n_qubits - i - 1).
        """
        for i in range(self.n_qubits // 2):
            target = self.n_qubits - i - 1
            qml.SWAP(wires=[i, target])

    def _apply_cp_entanglement(self) -> None:
        """Apply controlled-phase (CP) entanglement between nonadjacent qubits.

        For an even number of qubits, pairs qubit i with qubit i + n_qubits/2 using ControlledPhaseShift gates.
        """
        half = self.n_qubits // 2
        for i in range(half):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Quantile-Normalized Double Entanglement Map with Fixed Permutation.
        
        The 80-dimensional input vector is uniformly partitioned into layers (each with 10 features).
        In each layer l, for each qubit q, the feature at index (l*n_qubits + q) is first normalized via
            f(x) = a*x + b,
        and the rotation angle is computed as π * f(x). Paired R_z and R_x rotations encode the feature into the qubit.
        Following the rotations, a ring entanglement layer is applied, then a fixed permutation operator
        reorders the qubits, and finally a controlled-phase entanglement is applied to enhance global mixing.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each of the 8 layers sequentially
        for layer in range(self.n_layers):
            # Encode features for the current layer
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                # Robust quantile normalization: f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                # Compute rotation angle
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # First entanglement stage: fixed ring entanglement
            self._apply_ring_entanglement()
            
            # Apply fixed permutation operator
            self._apply_fixed_permutation()
            
            # Second entanglement stage: controlled-phase entanglement
            self._apply_cp_entanglement()
