import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutationEnhancedGlobalEntanglementMap(BaseFeatureMap):
    """Cyclic-Permutation Enhanced Global Entanglement Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (each with 10 features).
    Each feature is robustly normalized via a fixed linear function f(x) = a*x + b, where a and b are determined from
    the 10th and 90th percentiles of the training data. The normalized feature values are used to compute rotation
    angles as π * f(x), which are then applied through paired R_z and R_x rotations to encode the features into the
    quantum circuit without trainable parameters.

    For each layer, the following operations are performed sequentially:
      1. Apply paired rotations on each qubit corresponding to the features in that layer.
      2. Apply a fixed ring entanglement using cyclic CNOT gates for local mixing.
      3. Apply a cyclic permutation operator to reorder the qubits in a cyclic pattern.
      4. Apply a global entanglement layer using a complete graph controlled-phase (CP) entanglement operator
         that applies CP gates between every pair of qubits, thus promoting global correlations.

    The overall unitary mapping is given by:
      Φ(x) = ∏ₗ₌₁⁸ [ U_{CP}^{global} · P_{cyclic} · U_{ring}^{(l)} · ( ⊗₍q=1₎^(10) R_z(π·f(x₍ₗ₋₁₎*10+q)) R_x(π·f(x₍ₗ₋₁₎*10+q)) ) ] |0⟩,
    with f(x) = a*x + b.

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
      b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
      cp_phase (float): Phase angle for the controlled-phase global entanglement (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Cyclic-Permutation Enhanced Global Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
            b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
            cp_phase (float): Phase angle for the global CP entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For 10 qubits, this yields 8 layers
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply fixed ring entanglement using cyclic CNOT gates over the qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator to reorder the qubits in a cyclic pattern.

        This implementation performs a cyclic left shift by consecutively swapping adjacent qubits.
        After applying the swaps, the qubit at position 0 moves to the last position and all others shift left by one.
        """
        # Perform a series of SWAPs to achieve a cyclic left shift
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply global controlled-phase (CP) entanglement across all qubit pairs.

        This operator applies a ControlledPhaseShift gate between every pair of distinct qubits,
        creating a complete graph entanglement.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic-Permutation Enhanced Global Entanglement Map.

        The 80-dimensional PCA-reduced input vector is partitioned into 8 layers of 10 features each.
        For each layer, the following steps are performed in order:
          1. Each feature is normalized via f(x) = a*x + b and encoded with paired R_z and R_x rotations using an angle
             computed as π · f(x).
          2. A fixed ring entanglement layer is applied via cyclic CNOT gates for local mixing.
          3. A cyclic permutation operator reorders the qubits in a cyclic pattern.
          4. A global entanglement layer is applied using CP gates between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        for layer in range(self.n_layers):
            # Apply paired rotations for each qubit in the current layer
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                # Normalize the feature: f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                # Compute the rotation angle
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Apply fixed ring entanglement
            self._apply_ring_entanglement()
            
            # Apply cyclic permutation operator
            self._apply_cyclic_permutation()
            
            # Apply global CP entanglement
            self._apply_global_cp_entanglement()
