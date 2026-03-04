import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutationWithCZEnhancement(BaseFeatureMap):
    """Cyclic Permutation with CZ Enhancement.

    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit quantum circuit by uniformly
    interleaving the input features. Each qubit (q = 0,...,9) receives 8 features from indices {q, q+10, q+20, ..., q+70}.
    The encoding is applied in a dual-axis manner: the first 4 features on each qubit are processed via R_y rotations and
    the remaining 4 via R_x rotations, with each rotation angle computed as:

         angle = π * x + π/6

    This preserves the periodic structure of the normalized data. 
    
    The entanglement stage (V) is composed of several layers:
      - A local CNOT layer connecting adjacent qubits (offset = 1).
      - A medium-range CNOT layer connecting qubits separated by 2 (offset = 2).
      - An extended-range CNOT layer connecting qubits separated by 3 (offset = 3).
      - A controlled-phase (CP) layer using ControlledPhaseShift with phase π/2 at offset = 5 to capture long-range correlations.
      - An additional controlled-Z (CZ) layer connecting qubits with offset = 4 to capture complementary phase interactions.
    
    In the re-uploading stage (E'), a cyclic permutation with a shift of 2 (modulo 8) is applied to the feature indices,
    thereby reassigning the feature-to-qubit mapping and enhancing the Fourier spectral characteristics.
    
    The overall circuit is:
        |Φ(x)⟩ = E · V · E' |0⟩,
    where
        E  = ∏₍q=0₎⁹ [ ∏₍j=0₎³ R_y^(q)(π·x₍q+10j₎ + π/6) · ∏₍j=4₎⁷ R_x^(q)(π·x₍q+10j₎ + π/6) ],
        V  = ( ∏₍q=0₎⁹ CNOT₍q, (q+1) mod 10₎ ) · ( ∏₍q=0₎⁹ CNOT₍q, (q+2) mod 10₎ ) · ( ∏₍q=0₎⁹ CNOT₍q, (q+3) mod 10₎ ) · 
             ( ∏₍q=0₎⁹ CP₍q, (q+5) mod 10₎^(π/2) ) · ( ∏₍q=0₎⁹ CZ₍q, (q+4) mod 10₎ ),
        E' = ∏₍q=0₎⁹ [ ∏₍j=0₎³ R_y^(q)(π·x₍q+10((j+2) mod 8)₎ + π/6) · ∏₍j=4₎⁷ R_x^(q)(π·x₍q+10((j+2) mod 8)₎ + π/6) ].

    All operations are non-trainable and linear.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for the rotation angles (default: π).
        rotation_offset (float): Fixed offset added to each rotation (default: π/6).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default: π/2).
        cyclic_shift (int): Cyclic shift (mod 8) applied in the re-uploading stage (default: 2).
        weight_order (list or None): Optional custom ordering for feature indices. If None, the default ordering
                                     w(q, j) = q + n_qubits * j is used.
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/6,
                 cp_phase: float = np.pi/2,
                 cyclic_shift: int = 2,
                 weight_order: list = None) -> None:
        """Initialize the Cyclic Permutation with CZ Enhancement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotation angles. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/6.
            cp_phase (float, optional): Phase for the CP layer. Defaults to π/2.
            cyclic_shift (int, optional): Cyclic shift for re-uploading stage. Defaults to 2.
            weight_order (list, optional): Custom ordering for feature indices. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.cp_phase = cp_phase
        self.cyclic_shift = cyclic_shift
        self.weight_order = weight_order

        # Set fixed entanglement offsets
        self.cnot_offset1 = 1  # adjacent CNOT layer
        self.cnot_offset2 = 2  # next-nearest neighbor CNOT layer
        self.cnot_offset3 = 3  # extended-range CNOT layer
        self.cp_offset = 5     # CP entanglement layer offset
        self.cz_offset = 4     # CZ entanglement layer offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Permutation with CZ Enhancement feature map.
        
        The input x must be an 80-dimensional numpy array (normalized to [0, 1]).
        
        The circuit consists of an initial encoding layer E, an entanglement stage V, and a re-uploading encoding layer E'.
        
        E: For each qubit q, for j = 0 to 3, apply R_y with angle = rotation_scaling * x[index] + rotation_offset, where
             index = q + n_qubits * j (or use weight_order if provided);
             for j = 4 to 7, apply R_x with the same angle formula.
        
        V: Apply the following sequentially:
             - CNOT layer with offset = cnot_offset1 (adjacent qubits),
             - CNOT layer with offset = cnot_offset2 (next-nearest neighbors),
             - CNOT layer with offset = cnot_offset3 (extended-range neighbors),
             - CP layer with ControlledPhaseShift using phase cp_phase and offset = cp_offset,
             - CZ layer with offset = cz_offset.
        
        E': For each qubit q, apply a cyclic permutation with shift = cyclic_shift modulo 8 to the feature indices, then
             re-apply the same rotations as in E.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # E: Initial Encoding
        for q in range(self.n_qubits):
            # For j = 0 to 3: R_y rotations
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For j = 4 to 7: R_x rotations
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
        
        # V: Entanglement Stage
        # CNOT layer with offset = 1
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CNOT layer with offset = 2
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CNOT layer with offset = 3
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset3) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CP layer with offset = 5
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        # CZ layer with offset = 4
        for q in range(self.n_qubits):
            target = (q + self.cz_offset) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # E': Re-uploading Encoding with Cyclic Permutation (shift = cyclic_shift modulo 8)
        for q in range(self.n_qubits):
            # For j = 0 to 3: R_y rotations
            for j in range(4):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For j = 4 to 7: R_x rotations
            for j in range(4, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
