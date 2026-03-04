import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingRotationOrderWithGlobalZZPhaseMixing(BaseFeatureMap):
    """Alternating Rotation Order with Global ZZ Phase Mixing feature map.

    This feature map partitions an 80-dimensional input (from PCA reduction) into 8 groups (layers) of 10 features each.
    Each layer l uses its own robust normalization function f_l(x) = a_l * x + b_l, with parameters a_l and b_l derived
    from the 10th and 90th percentiles of the corresponding group to ensure proper scaling.

    For each layer, the encoding on each qubit q is as follows:
      1. Apply a fixed phase offset operator R_z^(offset)(phi) with a hardware-calibrated angle 'offset_phi'.
      2. For odd-numbered layers (l = 1, 3, 5, 7): apply R_x(π·f_l(x)) followed by R_z(π·f_l(x)).
         For even-numbered layers (l = 2, 4, 6, 8): apply R_z(π·f_l(x)) followed by R_x(π·f_l(x)).

    After the single-qubit rotations in the layer, a local ring entanglement operator (implemented via cyclic CNOT gates)
    is applied, followed by a cyclic permutation operator that reorders the qubits in a cyclic left-shift manner to align optimally
    with native hardware connectivity.

    Once all layers are applied sequentially, two global operations are performed:
      - A global CP entanglement layer is applied by imposing controlled-phase gates between every pair of qubits.
      - Finally, a global ZZ entanglement (via Ising ZZ interactions) is applied to further mix qubit phases.

    The overall unitary is then given by:
      Φ(x) = U_ZZ^(global) · U_CP^(global) · [∏_{l=1}^{8} ( P_cyclic · U_ring^(l) · (⊗_{q=1}^{10} { R_z^(offset)(phi) · (Rotation order)} ) )] |0⟩,
    where the rotation order is R_x then R_z for odd layers and R_z then R_x for even layers, and f_l(x)=a_l*x+b_l.

    Hyperparameters:
      n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
      a_list (array-like): Array of slopes [a_1, ..., a_8] for the normalization functions of each layer (default: ones).
      b_list (array-like): Array of intercepts [b_1, ..., b_8] for the normalization functions of each layer (default: zeros).
      offset_phi (float): Phase offset for the R_z^(offset) gate (default: π/8).
      cp_phase_global (float): Phase angle for the global CP entanglement (default: π/4).
      zz_phase (float): Phase angle for the global ZZ entanglement (default: π/8).
    """

    def __init__(self, n_qubits: int = 10, a_list: np.ndarray = None, b_list: np.ndarray = None,
                 offset_phi: float = np.pi/8, cp_phase_global: float = np.pi/4, zz_phase: float = np.pi/8) -> None:
        """Initialize the Alternating Rotation Order with Global ZZ Phase Mixing feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a_list (np.ndarray): 1D array of slopes for normalization for each layer; if None, defaults to ones.
            b_list (np.ndarray): 1D array of intercepts for normalization for each layer; if None, defaults to zeros.
            offset_phi (float): Phase offset for the R_z^(offset) gate (default: π/8).
            cp_phase_global (float): Phase angle for the global CP entanglement (default: π/4).
            zz_phase (float): Phase angle for the global ZZ entanglement (default: π/8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  
        # Set normalization parameters for each layer
        if a_list is None:
            self.a_list = np.ones(self.n_layers)
        else:
            a_list = np.array(a_list)
            if a_list.shape[0] != self.n_layers:
                raise ValueError(f"a_list must have length {self.n_layers}, but got {a_list.shape[0]}.")
            self.a_list = a_list
        if b_list is None:
            self.b_list = np.zeros(self.n_layers)
        else:
            b_list = np.array(b_list)
            if b_list.shape[0] != self.n_layers:
                raise ValueError(f"b_list must have length {self.n_layers}, but got {b_list.shape[0]}.")
            self.b_list = b_list
        self.offset_phi = offset_phi
        self.cp_phase_global = cp_phase_global
        self.zz_phase = zz_phase
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply a local ring entanglement using cyclic CNOT gates on the current qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator (cyclic left shift) on the qubit register."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase entanglement layer over the entire qubit register.

        This applies a ControlledPhaseShift between every pair of distinct qubits.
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
        """Construct the quantum circuit for the Alternating Rotation Order with Global ZZ Phase Mixing feature map.
        
        The input vector x (shape (80,)) is divided into 8 layers. For each layer l (1-indexed):
          - The features are normalized using f_l(x) = a_l*x + b_l.
          - For each qubit in the layer, first apply a fixed offset R_z rotation with angle offset_phi.
          - Then, if the layer is odd, apply R_x(π·f_l(x)) followed by R_z(π·f_l(x)); if even, apply R_z(π·f_l(x)) followed by R_x(π·f(x)).
          - A local ring entanglement (cyclic CNOTs) is applied after the single-qubit rotations.
          - A cyclic permutation operator is then applied to reorder the qubits.
        After processing all layers sequentially, a global CP entanglement layer is applied,
        followed by a global ZZ entanglement layer.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each layer
        for l in range(self.n_layers):
            # For each qubit in the current layer
            for q in range(self.n_qubits):
                feature_index = l * self.n_qubits + q
                # Normalize the feature using the layer-specific parameters
                normalized_value = self.a_list[l] * x[feature_index] + self.b_list[l]
                angle = self.feature_scale * normalized_value
                # Apply the fixed offset rotation R_z^(offset)(phi)
                qml.RZ(phi=self.offset_phi, wires=q)
                # Apply the rotation sequence depending on layer parity
                if (l + 1) % 2 == 1:  # odd-numbered layer: R_x then R_z
                    qml.RX(phi=angle, wires=q)
                    qml.RZ(phi=angle, wires=q)
                else:  # even-numbered layer: R_z then R_x
                    qml.RZ(phi=angle, wires=q)
                    qml.RX(phi=angle, wires=q)
            # Apply local ring entanglement
            self._apply_ring_entanglement()
            # Apply cyclic permutation operator
            self._apply_cyclic_permutation()
        
        # Apply global CP entanglement over the entire register
        self._apply_global_cp_entanglement()
        # Apply global ZZ entanglement over the entire register
        self._apply_global_zz_entanglement()
