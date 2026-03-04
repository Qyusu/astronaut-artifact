import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridAlternatingAndScaledMapWithGlobalZZMixer(BaseFeatureMap):
    """Hybrid Alternating and Scaled Map with Global ZZ Mixer feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by uniformly partitioning it into 8 layers of 10 features each.
    Each feature is normalized using a fixed linear function f(x) = a*x + b, where a and b are derived from the 10th and 90th
    percentiles of the training data. Each layer l is further modulated by a scaling factor αₗ (provided via 'layer_scales'),
    which is typically determined from PCA variance analysis.

    Within each layer, the rotation operations are applied in an alternating order. For odd-numbered layers (when considering
    one-indexing, i.e. layers 1, 3, 5, 7), the qubits are rotated with Rₓ(π·αₗ·f(x)) followed by R_z(π·αₗ·f(x)). For even-numbered
    layers (2, 4, 6, 8), the order is reversed (R_z then Rₓ).

    After the single-qubit rotations in each layer, a local ring entanglement operator is applied via cyclic CNOT gates to
    mix adjacent qubits. Next, a hardware-optimized cyclic permutation operator (implemented via sequential SWAPs to perform a
    cyclic left shift) redistributes the qubit states. Finally, two global operations are applied over the full register:
      - A global controlled-phase (CP) entanglement layer that applies ControlledPhaseShift gates between every pair of qubits,
      - A global ZZ entanglement layer that applies IsingZZ interactions between every pair of qubits, thereby enforcing uniform
        ZZ couplings.

    The overall unitary transformation is given by:
      Φ(x) = U_ZZ^(global) · U_CP^(global) · [∏_{l=1}^{8} ( P_cyclic · U_ring^(l) · ( ⨂_{q=1}^{10} R_{order}(π·αₗ·f(x_{(l-1)*10+q}) ) ) )] |0⟩,
    where the rotation order R_{order} is defined as:
      - For odd layers: Rₓ then R_z
      - For even layers: R_z then Rₓ
    and f(x)=a*x+b.

    Hyperparameters:
      n_qubits      (int): Number of qubits (default: 10). Must evenly divide 80.
      a             (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
      b             (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
      layer_scales  (np.ndarray): 1D array of scaling factors [α₁, ..., α₈] for each layer. If None, defaults to ones.
      cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
      zz_phase      (float): Phase angle for the global ZZ entanglement layer (default: π/8).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0,
                 layer_scales: np.ndarray = None, cp_phase_global: float = np.pi/4,
                 zz_phase: float = np.pi/8) -> None:
        """Initialize the Hybrid Alternating and Scaled Map with Global ZZ Mixer feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x)=a*x+b (default: 1.0).
            b (float): Intercept for f(x)=a*x+b (default: 0.0).
            layer_scales (np.ndarray): Array of layer-dependent scaling factors of length (80/n_qubits).
                If None, defaults to an array of ones.
            cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
            zz_phase (float): Phase angle for the global ZZ entanglement layer (default: π/8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For a 10-qubit simulator, this yields 8 layers
        self.a = a
        self.b = b
        self.cp_phase_global = cp_phase_global
        self.zz_phase = zz_phase
        self.feature_scale = np.pi
        if layer_scales is None:
            self.layer_scales = np.ones(self.n_layers)
        else:
            layer_scales = np.array(layer_scales)
            if layer_scales.shape[0] != self.n_layers:
                raise ValueError(f"layer_scales must have length {self.n_layers}, but got {layer_scales.shape[0]}.")
            self.layer_scales = layer_scales

    def _apply_ring_entanglement(self) -> None:
        """Apply a local ring entanglement using cyclic CNOT gates on the current qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) to reorder the qubits."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase entanglement layer over the entire qubit register.

        This is implemented by applying a ControlledPhaseShift gate between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_global, wires=[i, j])

    def _apply_global_zz_entanglement(self) -> None:
        """Apply a global ZZ entanglement layer over the entire qubit register.

        This is implemented by applying an IsingZZ gate between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.IsingZZ(phi=self.zz_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Alternating and Scaled Map with Global ZZ Mixer feature map.
        
        The input vector x (with 80 elements) is divided into 8 layers (each with 10 features).
        For each layer l (0-indexed):
          - Each feature is normalized using f(x) = a*x + b.
          - The rotation angle for each feature is computed as π · αₗ · f(x), where αₗ is the layer-dependent scaling factor.
          - For odd-numbered layers (when using 1-indexing, i.e. l+1 is odd), the rotations are applied in the order:
                Rₓ(π · αₗ · f(x)) then R_z(π · αₗ · f(x)).
            For even-numbered layers (l+1 even), the rotations are applied in the reversed order:
                R_z(π · αₗ · f(x)) then Rₓ(π · αₗ · f(x)).
          - After the single-qubit rotations in the layer, a local ring entanglement is applied via cyclic CNOT gates.
          - A cyclic permutation operator (cyclic left-shift) is then applied to further mix the qubit states.
        After processing all layers sequentially, a global CP entanglement layer is applied, followed by a global ZZ entanglement
        layer to enhance inter-qubit correlations.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Process each layer sequentially
        for l in range(self.n_layers):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Normalize the feature using f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                # Compute the rotation angle scaled by the layer-dependent factor
                angle = self.feature_scale * self.layer_scales[l] * normalized_value
                # Apply rotations in alternating order based on layer index (1-indexed)
                if (l + 1) % 2 == 1:  # Odd-numbered layer: Rₓ then R_z
                    qml.RX(phi=angle, wires=q)
                    qml.RZ(phi=angle, wires=q)
                else:  # Even-numbered layer: R_z then Rₓ
                    qml.RZ(phi=angle, wires=q)
                    qml.RX(phi=angle, wires=q)
            
            # Apply local ring entanglement for the current layer
            self._apply_ring_entanglement()
            
            # Apply cyclic permutation operator for the current layer
            self._apply_cyclic_permutation()
        
        # Apply global CP entanglement over the entire qubit register
        self._apply_global_cp_entanglement()
        
        # Apply global ZZ entanglement over the entire qubit register
        self._apply_global_zz_entanglement()
