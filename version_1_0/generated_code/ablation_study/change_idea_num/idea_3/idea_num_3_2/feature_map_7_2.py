import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerDependentScalingWithAlternatingRotationOrder(BaseFeatureMap):
    """Layer-Dependent Scaling with Alternating Rotation Order feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by first normalizing the data via the linear
    function f(x) = a*x + b, where the parameters a and b are derived from the 10th and 90th percentiles of the data.
    The normalized data is then evenly partitioned into 8 layers (groups) of 10 features each. Each layer l is further
    modulated by its fixed scaling factor αₗ (provided in 'layer_scales').

    Within each layer, the rotation operations are applied in an alternating order: for odd-numbered layers (l = 1, 3, ...),
    the rotations are performed as Rₓ followed by R_z, and for even-numbered layers (l = 2, 4, ...), the order is reversed
    (R_z then Rₓ). In each case, the rotation angles are computed as π · αₗ · f(x), ensuring non-trainable, linear encoding.

    After the single-qubit rotations of each layer, a local ring entanglement is applied using cyclic CNOT gates to mix
    adjacent qubit states. A cyclic permutation operator (implemented via sequential SWAPs to achieve a cyclic left shift)
    is then used to further distribute quantum correlations. Finally, a global controlled-phase (CP) entanglement layer is
    applied across the entire qubit register to consolidate inter-qubit relationships while keeping the circuit shallow.

    Overall, the feature map implements the unitary transformation:

      Φ(x) = U_CP^(global) · [∏_(l=1)^8 ( P_cyclic · U_ring^(l) · ( ⨂_(q=1)^(10) R_{order} (π · αₗ · f(x_{(l-1)*10+q}) ) ) )] |0⟩,

    where R_{order} denotes the alternating rotation order:
      - For odd layers: Rₓ then R_z
      - For even layers: R_z then Rₓ
    and f(x) = a*x + b.

    Hyperparameters:
      n_qubits   (int): Number of qubits (default: 10). Must evenly divide 80.
      a          (float): Slope for f(x)=a*x+b (default: 1.0).
      b          (float): Intercept for f(x)=a*x+b (default: 0.0).
      layer_scales (np.ndarray): 1D array of scaling factors [α₁, ..., α₈] for each layer. If None, defaults to ones.
      cp_phase_global (float): Phase angle for the global controlled-phase entanglement (default: π/4).
    """
    
    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, layer_scales: np.ndarray = None,
                 cp_phase_global: float = np.pi/4) -> None:
        """Initialize the Layer-Dependent Scaling with Alternating Rotation Order feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
            b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
            layer_scales (np.ndarray): Array of layer-dependent scaling factors of length (80/n_qubits).
                If None, defaults to an array of ones.
            cp_phase_global (float): Phase angle for the global CP entanglement layer (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # e.g., 8 layers if n_qubits = 10
        self.a = a
        self.b = b
        self.cp_phase_global = cp_phase_global
        self.feature_scale = np.pi
        
        if layer_scales is None:
            self.layer_scales = np.ones(self.n_layers)
        else:
            layer_scales = np.array(layer_scales)
            if layer_scales.shape[0] != self.n_layers:
                raise ValueError(f"layer_scales must have length {self.n_layers}, but got {layer_scales.shape[0]}.")
            self.layer_scales = layer_scales

    def _apply_ring_entanglement(self) -> None:
        """Apply a local ring entanglement using cyclic CNOT gates on the qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left-shift) on the qubit register."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase entanglement layer over the entire qubit register.

        This is implemented by applying a ControlledPhaseShift gate between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase_global, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layer-Dependent Scaling with Alternating Rotation Order feature map.
        
        The input vector x (with 80 elements) is divided into 8 layers. For each layer l (0-indexed):
          - Each feature is normalized using f(x) = a*x + b and scaled by the layer-dependent factor αₗ.
          - For odd-numbered layers (l even, when 1-indexed l is odd), the rotation order is Rₓ then R_z;
            for even-numbered layers (l odd), the order is reversed: R_z then Rₓ.
          - Each rotation uses an angle computed as π · αₗ · f(x).
          - After the single-qubit rotations, a local ring entanglement (cyclic CNOT gates) is applied.
          - A cyclic permutation operator reorders the qubits (cyclic left-shift) to enhance local mixing.
        After processing all layers sequentially, a global CP entanglement layer interconnects all qubits.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each layer sequentially
        for l in range(self.n_layers):
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Compute normalized value f(x) = a*x + b
                normalized_value = self.a * x[feature_index] + self.b
                # Scale the rotation angle by the layer-dependent factor
                angle = self.feature_scale * self.layer_scales[l] * normalized_value
                # Apply rotations in alternating order based on layer parity (1-indexed)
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
        
        # Apply a single global CP entanglement layer over the entire qubit register
        self._apply_global_cp_entanglement()
