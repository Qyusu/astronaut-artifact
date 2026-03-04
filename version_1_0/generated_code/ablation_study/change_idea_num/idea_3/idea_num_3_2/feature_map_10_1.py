import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ConsistentRotationWithStdNormalizationAndMidCircuitGlobalZZEntanglement(BaseFeatureMap):
    """Consistent Rotation with Std-Normalization and Mid-Circuit Global ZZ Entanglement feature map.
    
    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (each with 10 features).
    Each feature is normalized using a standard-deviation based linear function:
        f(x) = (x - μ) / σ,
    where μ and σ are computed from the training data (typically from the 5th and 95th percentiles or similar robust statistics).
    The normalized features are encoded by applying a fixed sequence of rotation gates: an Rₓ rotation followed by an
    R_z rotation, each with an angle equal to π · f(x). This consistent rotation order ensures uniform state preparation.
    
    In each layer, after the single-qubit rotations, a local ring entanglement operation is applied via cyclic CNOT gates,
    followed by a cyclic permutation operator (implemented via sequential SWAPs) to reorganize the qubits in a way that
    optimizes local mixing based on the hardware connectivity. A mid-circuit global ZZ entanglement layer (using IsingZZ
    interactions with a specified phase) is applied after the first 4 layers to capture cross-group correlations.
    Finally, a global CP entanglement layer (using ControlledPhaseShift gates arranged in a complete graph) is applied to
    consolidate inter-qubit correlations across the entire register.
    
    The overall unitary transformation is given by:

        Φ(x) = U_CP^(global) · [∏_{l=5}^{8} (P_cyclic · U_ring^(l) · (⊗_{q=1}^{10} R_x(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q}))) )]
                 · U_ZZ^(mid) · [∏_{l=1}^{4} (P_cyclic · U_ring^(l) · (⊗_{q=1}^{10} R_x(π·f(x_{(l-1)*10+q})) R_z(π·f(x_{(l-1)*10+q}))) )] |0⟩,

    where f(x) = (x - μ) / σ.

    Hyperparameters:
      n_qubits        (int): Number of qubits (default: 10). Must evenly divide 80.
      μ               (float): Mean used for normalization (default: 0.0).
      σ               (float): Standard deviation used for normalization (default: 1.0).
      mid_zz_phase    (float): Phase angle for the mid-circuit global ZZ entanglement (default: π/8).
      cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
    """
    
    def __init__(self, n_qubits: int = 10, mu: float = 0.0, sigma: float = 1.0, mid_zz_phase: float = np.pi/8, cp_phase_global: float = np.pi/4) -> None:
        """Initialize the Consistent Rotation with Std-Normalization and Mid-Circuit Global ZZ Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            mu (float): Mean (μ) for the normalization function f(x) = (x - μ) / σ (default: 0.0).
            sigma (float): Standard deviation (σ) for the normalization function (default: 1.0).
            mid_zz_phase (float): Phase angle for the mid-circuit global ZZ entanglement (default: π/8).
            cp_phase_global (float): Phase angle for the global CP entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # Expected to be 8 layers
        self.mu = mu
        self.sigma = sigma
        self.mid_zz_phase = mid_zz_phase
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

    def _apply_global_zz_entanglement(self) -> None:
        """Apply a mid-circuit global ZZ entanglement layer over the qubit register.

        This is implemented by applying IsingZZ gates between every pair of distinct qubits with the specified phase.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.IsingZZ(phi=self.mid_zz_phase, wires=[i, j])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase (CP) entanglement layer over the entire qubit register.

        This is implemented by applying ControlledPhaseShift gates between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_global, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Consistent Rotation with Std-Normalization and Mid-Circuit Global ZZ Entanglement feature map.
        
        The input vector x (of shape (80,)) is uniformly partitioned into 8 layers of 10 features each.
        For each layer, each feature is normalized using f(x) = (x - μ) / σ and the rotation angle is computed as
        angle = π · f(x). The single-qubit rotations are consistently applied in the order: Rₓ then R_z.
        
        The circuit is structured in two blocks:
          - First block (layers 1 to 4): The qubits are processed with their corresponding rotations, followed by a
            local ring entanglement and a cyclic permutation.
          - A mid-circuit global ZZ entanglement layer is then applied to capture cross-layer correlations.
          - Second block (layers 5 to 8): The remaining layers are processed similarly with rotations, ring entanglement,
            and cyclic permutation.
          - Finally, a global CP entanglement layer is applied over the entire qubit register.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process layers 1 to 4 (l = 0 to 3)
        for l in range(0, 4):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Normalize the feature: f(x) = (x - μ) / σ
                normalized_value = (x[feature_index] - self.mu) / self.sigma
                angle = self.feature_scale * normalized_value
                # Apply consistent rotation order: Rₓ then R_z
                qml.RX(phi=angle, wires=q)
                qml.RZ(phi=angle, wires=q)
            self._apply_ring_entanglement()
            self._apply_cyclic_permutation()
        
        # Apply mid-circuit global ZZ entanglement
        self._apply_global_zz_entanglement()
        
        # Process layers 5 to 8 (l = 4 to 7)
        for l in range(4, self.n_layers):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                normalized_value = (x[feature_index] - self.mu) / self.sigma
                angle = self.feature_scale * normalized_value
                qml.RX(phi=angle, wires=q)
                qml.RZ(phi=angle, wires=q)
            self._apply_ring_entanglement()
            self._apply_cyclic_permutation()
        
        # Apply global CP entanglement over the entire qubit register
        self._apply_global_cp_entanglement()
