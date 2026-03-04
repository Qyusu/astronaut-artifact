import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualAxisMapWithStandardEntanglementAndMinimalCyclicShift(BaseFeatureMap):
    """Optimized Dual-Axis Map with Standard Entanglement and Minimal Cyclic Shift.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by uniformly
    interleaving the input features. Each qubit (q = 0, ..., 9) is assigned 8 features from indices
    {q, q+10, q+20, ..., q+70}. The encoding is performed via a symmetric dual-axis scheme:
      - The first 4 features on each qubit are encoded using R_y rotations
      - The remaining 4 features are encoded using R_x rotations
    with each rotation angle computed as:

         angle = (π * x) + (π/6)

    which preserves the normalized input’s periodicity.
    
    The entanglement stage (V) consists of:
      • A local CNOT layer (offset = 1) that connects each qubit to its adjacent neighbor
      • A medium-range CNOT layer (offset = 2) that connects each qubit to its next-nearest neighbor
      • A CP entanglement layer using ControlledPhaseShift with a phase of π/2 at an offset of 5
      • An extra CZ layer with a moderated phase of π/4 at an offset of 4, implemented via a diagonal unitary
        that applies a phase only on the |11⟩ state
    
    In the re-uploading stage (E'), a cyclic permutation with a one-position shift (i.e. shifting feature index by
    one modulo 8) is applied to reassign the feature-to-qubit mapping. This reinforces diverse inter-feature
    interactions and enhances the Fourier characteristics of the quantum state.
    
    Attributes:
        n_qubits (int): Number of qubits; default is 10.
        rotation_scaling (float): Scaling factor for rotations (multiplier for the input feature); default is π.
        rotation_offset (float): Fixed offset added to each rotation angle; default is π/6.
        cp_phase (float): Phase for the ControlledPhaseShift gate in the CP layer; default is π/2.
        cz_phase (float): Phase for the extra CZ layer (applied via a DiagonalQubitUnitary); default is π/4.
        cyclic_shift (int): Cyclic shift (mod 8) applied in the re-uploading stage; default is 1.
        weight_order (list or None): Optional custom ordering for feature indices; if None, defaults to uniform interleaving.
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/6,
                 cp_phase: float = np.pi/2,
                 cz_phase: float = np.pi/4,
                 cyclic_shift: int = 1,
                 weight_order: list = None) -> None:
        """Initialize the Optimized Dual-Axis Map with Standard Entanglement and Minimal Cyclic Shift.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/6.
            cp_phase (float, optional): Phase for the CP entanglement layer. Defaults to π/2.
            cz_phase (float, optional): Phase for the extra CZ layer. Defaults to π/4.
            cyclic_shift (int, optional): Cyclic shift (mod 8) for re-uploading stage. Defaults to 1.
            weight_order (list, optional): Custom ordering for feature indices. If None, defaults to uniform interleaving.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.cp_phase = cp_phase
        self.cz_phase = cz_phase
        self.cyclic_shift = cyclic_shift
        self.weight_order = weight_order

        # Fixed entanglement layer offsets
        self.cnot_offset1 = 1  # local CNOT layer (adjacent qubits)
        self.cnot_offset2 = 2  # medium-range CNOT layer (next-nearest neighbors)
        self.cp_offset = 5     # CP layer offset
        self.cz_offset = 4     # extra CZ layer offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Dual-Axis Map with Standard Entanglement and
        Minimal Cyclic Shift.
        
        The input x is expected to be an 80-dimensional numpy array (normalized to [0,1]). The circuit consists
        of three stages:
          E  : Initial Encoding
          V  : Entanglement Stage
          E' : Re-uploading Encoding with Cyclic Permutation
        
        E: For each qubit q (0 ≤ q < n_qubits):
             - For feature positions j = 0 to 3, apply R_y rotation with angle = rotation_scaling * x[index] + rotation_offset,
               where index = q + n_qubits * j (or a custom ordering is used if provided).
             - For feature positions j = 4 to 7, apply R_x rotation with the same angle formula.
        
        V: For each qubit q, sequentially apply:
             - A CNOT gate with target (q + cnot_offset1) mod n_qubits,
             - A CNOT gate with target (q + cnot_offset2) mod n_qubits,
             - A ControlledPhaseShift gate with phase cp_phase with target (q + cp_offset) mod n_qubits,
             - An extra CZ layer implemented via DiagonalQubitUnitary with diagonal [1, 1, 1, exp(i * cz_phase)] on qubits
               [q, (q + cz_offset) mod n_qubits].
        
        E': For each qubit q, re-upload the encoding with a cyclic permutation: for each feature index j,
             new_index = q + n_qubits * ((j + cyclic_shift) mod 8), and then apply the same dual-axis rotation
             as in E (R_y for j in {0,...,3} and R_x for j in {4,...,7}).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # Stage E: Initial Encoding
        for q in range(self.n_qubits):
            # R_y rotations for j=0 to 3
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(angle, wires=[q])
            # R_x rotations for j=4 to 7
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(angle, wires=[q])
        
        # Stage V: Entanglement
        # CNOT layer with offset = 1
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CNOT layer with offset = 2
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CP layer with offset = cp_offset
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(self.cp_phase, wires=[q, target])
        # Extra CZ layer with offset = cz_offset using a diagonal unitary with phase cz_phase
        for q in range(self.n_qubits):
            target = (q + self.cz_offset) % self.n_qubits
            diag = np.array([1, 1, 1, np.exp(1j * self.cz_phase)])
            qml.DiagonalQubitUnitary(diag, wires=[q, target])
        
        # Stage E': Re-uploading Encoding with Cyclic Permutation (shift by cyclic_shift mod 8)
        for q in range(self.n_qubits):
            # For j = 0 to 3, apply R_y rotations
            for j in range(4):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(angle, wires=[q])
            # For j = 4 to 7, apply R_x rotations
            for j in range(4, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(angle, wires=[q])


# End of OptimizedDualAxisMapWithStandardEntanglementAndMinimalCyclicShift feature map implementation







































































































































































































































































