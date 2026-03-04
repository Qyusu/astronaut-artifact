import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutationEnhancedGlobalEntanglementMap(BaseFeatureMap):
    """Cyclic-Permutation Enhanced Global Entanglement Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (each with 10 features).
    Each feature is normalized via a fixed linear function f(x) = a*x + b, where a and b are derived from the 10th
    and 90th percentiles of the training data, ensuring that the rotation angles (π·f(x)) remain within an optimal
    range. The normalized features drive paired R_z and R_x rotations, encoding the data in a strictly non-trainable,
    linear manner.

    For each layer, the following operations are applied sequentially:
      1. Each qubit is rotated via R_z and R_x with angles π·f(x), based on its assigned feature.
      2. A fixed ring entanglement is implemented using cyclic CNOT gates to mix adjacent qubits locally.
      3. A fixed symmetric permutation operator (implemented here by reversing the qubit order) redistributes
         the qubit states in accordance with hardware connectivity.
      4. A global entanglement layer is applied using controlled-phase (CP) gates between every pair of qubits,
         forming a complete graph that enhances global correlations.

    The overall unitary mapping is given by:
      Φ(x) = ∏ₗ₌₁⁸ [ U_CP^(global) · P_sym · U_ring^(l) · ( ⊗₍q=1₎^(10) R_z(π·f(x_{(l-1)*10+q})) R_x(π·f(x_{(l-1)*10+q})) ) ] |0⟩,
    with f(x)=a*x+b.

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      cp_phase (float): Phase angle for the global CP entanglement (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Cyclic-Permutation Enhanced Global Entanglement Map.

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
        self.n_layers = 80 // self.n_qubits  # For 10-qubit simulator, expect 8 layers
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply fixed ring entanglement using cyclic CNOT gates over the qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_symmetric_permutation(self) -> None:
        """Apply a fixed symmetric permutation operator by reversing the order of qubits."""
        for i in range(self.n_qubits // 2):
            target = self.n_qubits - i - 1
            qml.SWAP(wires=[i, target])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply global CP entanglement using ControlledPhaseShift gates between every pair of qubits."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic-Permutation Enhanced Global Entanglement Map.
        
        The 80-dimensional input vector is uniformly partitioned into 8 layers (of 10 features each).
        In each layer, the features are normalized via f(x)=a*x+b and encoded using paired R_z and R_x rotations
        with angles computed as π·f(x). Subsequently, a ring entanglement, a symmetric permutation, and a global
        CP entanglement are applied in sequence to enhance both local and global qubit correlations.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        for layer in range(self.n_layers):
            # Encode features with paired rotations
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Apply ring entanglement for local mixing
            self._apply_ring_entanglement()
            
            # Apply symmetric permutation operator
            self._apply_symmetric_permutation()
            
            # Apply global CP entanglement for global mixing
            self._apply_global_cp_entanglement()
